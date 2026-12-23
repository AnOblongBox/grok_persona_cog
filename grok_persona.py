import asyncio
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Optional

import aiohttp
import discord
from redbot.core import Config, app_commands, commands
from redbot.core.data_manager import cog_data_path

XAI_CHAT_COMPLETIONS_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_MODEL = "grok-3-mini"
DEFAULT_TEMPERATURE = 0.65
MAX_SCAN_PER_CHANNEL = 25000
MAX_USER_MESSAGES = 25000
MAX_EXAMPLE_CHARS = 25000
USER_MENTION_RE = re.compile(r"<@!?\d+>")

STYLE_RULES_HEADER = (
    "You MUST use the attached file. Do not ignore it.\n"
    "The attached file contains real chat messages (one per line).\n"
    "Generate exactly 1 new message that closely matches the style, tone, capitalization, grammar, sentence structure, and attitude of the messages in the attached file.\n"
    "Rules:\n"
    "- Base the message on the style of the attached file\n"
    "- Do not invent a different style\n"
    "- Match capitalization and grammar from the file\n"
    "- Keep the same level of roughness\n"
    "- Minimum of 10 words in the response; no filler, preambles, or padding to prevent short responses\n"
    "- One message only\n\n"
)


async def setup(bot: commands.Bot):
    await bot.add_cog(GrokPersona(bot))


class GrokPersona(commands.Cog):
    """Generate chat messages and replies using xAI Grok REST API via aiohttp.

    Prefix commands:
    - `[p]grokset status` — Show current model, API key state, style file stats, and random reply config.
    - `[p]grokset key <api_key>` — Set the xAI API key.
    - `[p]grokset model <model>` — Set the model name.
    - `[p]grokset file <path>` — Set the active style file path.
    - `[p]grokset file create <user> [channel]` — Export deduplicated plain-text messages.
    - `[p]grokset clearfile` — Clear the configured style file path.
    - `[p]grokset random ...` — Configure random contextual replies.

    Slash commands (Discord UI):
    `/mode`, `/generate [topic]`, `/respond` (plus @mention and random replies).
    """

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self.data_path: Path = cog_data_path(self)
        self.config = Config.get_conf(self, identifier=948271635, force_registration=True)
        self.config.register_global(
            api_key="",
            model=DEFAULT_MODEL,
            file_path="",
            random_enabled=False,
            random_chance=0.03,       # 3% chance per eligible message
            random_cooldown=300,      # seconds between random replies per channel
            random_channels=[],       # empty = all readable guild text channels
        )
        self._session: Optional[aiohttp.ClientSession] = None
        self._channel_last_random_reply: dict[int, float] = {}
        self._channel_locks: dict[int, asyncio.Lock] = {}

    async def cog_unload(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=60)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def _get_api_key(self) -> str:
        key = (await self.config.api_key()).strip()
        if key:
            return key
        return os.getenv("XAI_API_KEY", "").strip()

    @staticmethod
    def _clean_message_text(msg: discord.Message) -> Optional[str]:
        cleaned = USER_MENTION_RE.sub("", msg.content)
        cleaned = cleaned.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        if cleaned.lower().startswith("content:"):
            cleaned = cleaned[len("content:") :].strip()
        return cleaned or None

    @staticmethod
    def _dedupe_key(line: str) -> str:
        return re.sub(r"\s+", " ", line).strip().casefold()

    async def _load_style_examples(self) -> list[str]:
        raw_path = (await self.config.file_path()).strip()
        if not raw_path:
            return []

        path = Path(raw_path)
        if not path.exists() or not path.is_file():
            return []

        def _read_file() -> list[str]:
            text = path.read_text(encoding="utf-8", errors="replace")
            lines: list[str] = []

            if path.suffix.lower() == ".json":
                try:
                    data = json.loads(text)
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and item.get("content"):
                                line = re.sub(
                                    r"^content:\s*",
                                    "",
                                    str(item["content"]).replace("\n", " "),
                                    flags=re.IGNORECASE,
                                ).strip()
                                line = USER_MENTION_RE.sub("", line).strip()
                                if line:
                                    lines.append(line)
                            elif isinstance(item, str) and item.strip():
                                line = USER_MENTION_RE.sub("", item).strip()
                                if line:
                                    lines.append(line)
                        return lines
                except json.JSONDecodeError:
                    pass

            for raw_line in text.splitlines():
                line = USER_MENTION_RE.sub("", raw_line).strip()
                if line.lower().startswith("content:"):
                    line = line[len("content:") :].strip()
                if line:
                    lines.append(line)
            return lines

        lines = await asyncio.to_thread(_read_file)
        if not lines:
            return []

        selected: list[str] = []
        total_chars = 0
        for line in reversed(lines):
            if total_chars + len(line) + 1 > MAX_EXAMPLE_CHARS:
                break
            selected.append(line)
            total_chars += len(line) + 1
        selected.reverse()
        return selected

    async def _call_grok(self, system_prompt: str, user_prompt: str) -> str:
        api_key = await self._get_api_key()
        if not api_key:
            raise RuntimeError("No xAI API key configured. Use `[p]grokset key <api_key>` or set `XAI_API_KEY`.")

        model = (await self.config.model()).strip() or DEFAULT_MODEL
        session = await self._get_session()

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": DEFAULT_TEMPERATURE,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        async with session.post(XAI_CHAT_COMPLETIONS_URL, headers=headers, json=payload) as resp:
            body = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"xAI API error ({resp.status}): {body[:400]}")

            data = json.loads(body)
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("xAI API returned no choices.")
            message = choices[0].get("message") or {}
            content = (message.get("content") or "").strip()
            if not content:
                raise RuntimeError("xAI API returned an empty message.")
            return content

    @staticmethod
    async def _send_chunked(destination: Any, text: str, max_len: int = 1900, reference: Optional[discord.Message] = None):
        if len(text) <= max_len:
            await destination.send(text, reference=reference, mention_author=False)
            return

        chunks: list[str] = []
        current = ""
        for line in text.splitlines(keepends=True):
            if len(current) + len(line) > max_len:
                if current:
                    chunks.append(current)
                current = line
            else:
                current += line
        if current:
            chunks.append(current)

        for i, chunk in enumerate(chunks):
            ref = reference if i == 0 else None
            await destination.send(chunk, reference=ref, mention_author=False)

    async def _build_recent_context(self, channel: Any, limit: int = 12) -> str:
        if channel is None or not hasattr(channel, "history"):
            return "(no recent messages)"
        recent: list[str] = []
        async for msg in channel.history(limit=limit):
            if msg.author.bot:
                continue
            cleaned = self._clean_message_text(msg)
            if cleaned:
                recent.append(f"{msg.author.display_name}: {cleaned}")
        recent.reverse()
        return "\n".join(recent) if recent else "(no recent messages)"

    # ==================== Prefix Admin Commands ====================

    @commands.group(name="grokset")
    @commands.admin_or_permissions(administrator=True)
    async def grokset(self, ctx: commands.Context):
        """Configure Grok persona settings and plain-text style exports."""

    @grokset.command(name="status")
    async def grokset_status(self, ctx: commands.Context):
        """Show the active model, API key status, style file info, and random reply settings."""
        has_key = bool(await self._get_api_key())
        model = await self.config.model()
        file_path = (await self.config.file_path()).strip()
        if file_path:
            p = Path(file_path)
            if p.exists():
                lines = sum(1 for _ in p.open("r", encoding="utf-8", errors="replace"))
                file_info = f"`{p}` ({lines} lines, {p.stat().st_size:,} bytes)"
            else:
                file_info = f"`{p}` (missing on disk)"
        else:
            file_info = "*not set*"

        rand_enabled = await self.config.random_enabled()
        rand_chance = await self.config.random_chance()
        rand_cooldown = await self.config.random_cooldown()
        rand_channels = await self.config.random_channels()
        ch_text = ", ".join(f"<#{cid}>" for cid in rand_channels) if rand_channels else "all readable"

        await ctx.send(
            f"API key configured: **{'yes' if has_key else 'no'}**\n"
            f"Model: `{model}` (temp `{DEFAULT_TEMPERATURE}`)\n"
            f"Style file: {file_info}\n"
            f"Random replies: **{'on' if rand_enabled else 'off'}** "
            f"(chance: `{rand_chance:.1%}`, cooldown: `{rand_cooldown}s`, channels: {ch_text})"
        )

    @grokset.command(name="key")
    async def grokset_key(self, ctx: commands.Context, api_key: str):
        """Set the xAI API key."""
        await self.config.api_key.set(api_key.strip())
        try:
            await ctx.message.delete()
        except discord.HTTPException:
            pass
        await ctx.send("Saved xAI API key.", delete_after=10)

    @grokset.command(name="model")
    async def grokset_model(self, ctx: commands.Context, model: str):
        """Set the xAI model name (e.g., grok-3-mini)."""
        await self.config.model.set(model.strip())
        await ctx.send(f"Model set to `{model.strip()}`.")

    @grokset.command(name="clearfile")
    async def grokset_clearfile(self, ctx: commands.Context):
        """Clear the configured style file path."""
        await self.config.file_path.set("")
        await ctx.send("Cleared the active style file path.")

    @grokset.group(name="random")
    async def grokset_random(self, ctx: commands.Context):
        """Configure random contextual replies in channels."""

    @grokset_random.command(name="enable")
    async def grokset_random_enable(self, ctx: commands.Context):
        """Enable random contextual replies."""
        await self.config.random_enabled.set(True)
        await ctx.send("Random replies enabled.")

    @grokset_random.command(name="disable")
    async def grokset_random_disable(self, ctx: commands.Context):
        """Disable random contextual replies."""
        await self.config.random_enabled.set(False)
        await ctx.send("Random replies disabled.")

    @grokset_random.command(name="chance")
    async def grokset_random_chance(self, ctx: commands.Context, chance: float):
        """Set reply probability per eligible message (0.0 to 1.0, e.g., 0.05 for 5%)."""
        clamped = max(0.0, min(1.0, chance))
        await self.config.random_chance.set(clamped)
        await ctx.send(f"Random reply chance set to `{clamped:.1%}`.")

    @grokset_random.command(name="cooldown")
    async def grokset_random_cooldown(self, ctx: commands.Context, seconds: int):
        """Set minimum seconds between random replies per channel."""
        seconds = max(0, seconds)
        await self.config.random_cooldown.set(seconds)
        await ctx.send(f"Random reply cooldown set to `{seconds}s`.")

    @grokset_random.command(name="channel")
    async def grokset_random_channel(self, ctx: commands.Context, channel: Optional[discord.TextChannel] = None):
        """Toggle a channel in the random reply allowlist (no channel = allow all readable)."""
        if channel is None:
            await self.config.random_channels.set([])
            await ctx.send("Random replies now allowed in all readable text channels.")
            return

        channels = list(await self.config.random_channels())
        if channel.id in channels:
            channels.remove(channel.id)
            action = "Removed"
        else:
            channels.append(channel.id)
            action = "Added"
        await self.config.random_channels.set(channels)
        await ctx.send(f"{action} {channel.mention} for random replies.")

    @grokset.group(name="file")
    async def grokset_file(self, ctx: commands.Context):
        """Manage the local style file path or generate a plain-text export."""

    @grokset_file.command(name="path")
    async def grokset_file_path(self, ctx: commands.Context, *, file_path: str):
        """Set the active style file path on disk."""
        cleaned = file_path.strip().strip('"').strip("'")
        await self.config.file_path.set(cleaned)
        await ctx.send(f"Style file path set to `{cleaned}`.")

    @grokset_file.command(name="create")
    @commands.guild_only()
    async def grokset_file_create(
        self,
        ctx: commands.Context,
        target_user: discord.User,
        channel: Optional[discord.TextChannel] = None,
    ):
        """Export up to 25000 deduplicated plain-text lines from @user."""
        guild = ctx.guild
        me = guild.me
        if me is None:
            await ctx.send("Could not resolve bot member in this server.")
            return

        scope_text = f"in {channel.mention}" if channel is not None else "across readable channels"
        status_msg = await ctx.send(
            f"Scanning up to {MAX_SCAN_PER_CHANNEL:,} messages per channel {scope_text} for **{target_user}**..."
        )

        collected_with_ts: list[tuple[float, str]] = []
        seen_keys: set[str] = set()
        duplicates_skipped = 0
        channels_scanned = 0
        channels_to_scan = [channel] if channel is not None else guild.text_channels

        for ch in channels_to_scan:
            if len(collected_with_ts) >= MAX_USER_MESSAGES:
                break

            perms = ch.permissions_for(me)
            if not (perms.read_messages and perms.read_message_history):
                if channel is not None:
                    await ctx.send(f"I don't have permission to read message history in {ch.mention}.")
                    return
                continue

            channels_scanned += 1

            try:
                async for msg in ch.history(limit=MAX_SCAN_PER_CHANNEL):
                    if msg.author.id == target_user.id:
                        line = self._clean_message_text(msg)
                        if line is not None:
                            key = self._dedupe_key(line)
                            if key in seen_keys:
                                duplicates_skipped += 1
                                continue
                            seen_keys.add(key)
                            ts = msg.created_at.timestamp() if msg.created_at else 0.0
                            collected_with_ts.append((ts, line))
                            if len(collected_with_ts) >= MAX_USER_MESSAGES:
                                break
            except (discord.Forbidden, discord.HTTPException):
                continue

        collected_with_ts.sort(key=lambda pair: pair[0])
        lines = [line for _, line in collected_with_ts]

        self.data_path.mkdir(parents=True, exist_ok=True)
        out_path = self.data_path / f"{target_user.id}_messages.txt"
        content_out = "\n".join(lines) + ("\n" if lines else "")
        await asyncio.to_thread(out_path.write_text, content_out, encoding="utf-8")

        await self.config.file_path.set(str(out_path))

        file_size = out_path.stat().st_size
        await ctx.send(
            f"Saved **{len(lines)}** unique plain-text messages for **{target_user}** "
            f"(skipped **{duplicates_skipped}** duplicates) across **{channels_scanned}** channels "
            f"and set it as the active style file.\n"
            f"Path: `{out_path}` ({file_size:,} bytes)"
        )

        try:
            await status_msg.delete()
        except discord.HTTPException:
            pass

    # ==================== Slash Commands ====================

    @app_commands.command(name="mode", description="Show the active Grok model and style file.")
    async def slash_mode(self, interaction: discord.Interaction):
        model = await self.config.model()
        file_path = (await self.config.file_path()).strip() or "none"
        await interaction.response.send_message(
            f"Model: `{model}` (temp `{DEFAULT_TEMPERATURE}`)\nStyle file: `{file_path}`",
            ephemeral=True,
        )

    @app_commands.command(name="generate", description="Generate a message in the active user's style.")
    @app_commands.describe(topic="Optional topic or prompt to write about")
    async def slash_generate(self, interaction: discord.Interaction, topic: Optional[str] = None):
        await interaction.response.defer()
        examples = await self._load_style_examples()
        examples_block = "\n".join(f"- {line}" for line in examples) if examples else "(no style file loaded)"

        system_prompt = (
            f"{STYLE_RULES_HEADER}"
            f"Examples:\n{examples_block}"
        )
        user_prompt = topic.strip() if topic else "Write a natural Discord message."

        try:
            reply = await self._call_grok(system_prompt, user_prompt)
            await interaction.followup.send(reply[:2000])
        except Exception as exc:
            await interaction.followup.send(f"Error: {exc}")

    @app_commands.command(name="respond", description="Reply to recent channel messages in the active style.")
    async def slash_respond(self, interaction: discord.Interaction):
        await interaction.response.defer()
        context_block = await self._build_recent_context(interaction.channel, limit=12)
        if context_block == "(no recent messages)" and (
            interaction.channel is None or not hasattr(interaction.channel, "history")
        ):
            await interaction.followup.send("Cannot read message history in this channel.")
            return

        examples = await self._load_style_examples()
        examples_block = "\n".join(f"- {line}" for line in examples) if examples else "(no style file loaded)"

        system_prompt = (
            f"{STYLE_RULES_HEADER}"
            f"Examples:\n{examples_block}"
        )
        user_prompt = f"Recent chat:\n{context_block}\n\nWrite the next reply."

        try:
            reply = await self._call_grok(system_prompt, user_prompt)
            await interaction.followup.send(reply[:2000])
        except Exception as exc:
            await interaction.followup.send(f"Error: {exc}")

    # ==================== Mention & Random Reply Listener ====================

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        if message.author.bot or message.guild is None:
            return
        if message.mention_everyone:
            return

        ctx = await self.bot.get_context(message)
        if ctx.valid:
            return

        is_mentioned = self.bot.user is not None and self.bot.user.mentioned_in(message)
        if not is_mentioned:
            if not await self._should_random_reply(message):
                return
            await self._handle_random_reply(message)
            return

        cleaned_prompt = self._clean_message_text(message) or "Hey"
        examples = await self._load_style_examples()
        examples_block = "\n".join(f"- {line}" for line in examples) if examples else "(no style file loaded)"

        system_prompt = (
            f"{STYLE_RULES_HEADER}"
            f"Examples:\n{examples_block}"
        )

        try:
            async with message.channel.typing():
                reply = await self._call_grok(system_prompt, cleaned_prompt)
            await self._send_chunked(message.channel, reply, reference=message)
        except Exception as exc:
            await message.channel.send(f"Error: {exc}")

    async def _should_random_reply(self, message: discord.Message) -> bool:
        if not await self.config.random_enabled():
            return False
        if not (await self._get_api_key()):
            return False

        allowed_channels = await self.config.random_channels()
        if allowed_channels and message.channel.id not in allowed_channels:
            return False

        cleaned = self._clean_message_text(message)
        if not cleaned or len(cleaned) < 4:
            return False

        cooldown = await self.config.random_cooldown()
        now = time.monotonic()
        last = self._channel_last_random_reply.get(message.channel.id, 0.0)
        if now - last < cooldown:
            return False

        chance = await self.config.random_chance()
        return random.random() < chance

    async def _handle_random_reply(self, message: discord.Message):
        lock = self._channel_locks.setdefault(message.channel.id, asyncio.Lock())
        if lock.locked():
            return

        async with lock:
            cooldown = await self.config.random_cooldown()
            now = time.monotonic()
            if now - self._channel_last_random_reply.get(message.channel.id, 0.0) < cooldown:
                return
            self._channel_last_random_reply[message.channel.id] = now

            context_block = await self._build_recent_context(message.channel, limit=12)
            examples = await self._load_style_examples()
            examples_block = "\n".join(f"- {line}" for line in examples) if examples else "(no style file loaded)"

            system_prompt = (
                f"{STYLE_RULES_HEADER}"
                f"Examples:\n{examples_block}"
            )
            user_prompt = (
                f"Recent chat:\n{context_block}\n\n"
                f"Jump into the conversation and reply directly to {message.author.display_name}'s last message."
            )

            try:
                async with message.channel.typing():
                    reply = await self._call_grok(system_prompt, user_prompt)
                await self._send_chunked(message.channel, reply, reference=message)
            except Exception:
                # Reset cooldown slightly on failure so a transient error doesn't mute the channel
                self._channel_last_random_reply[message.channel.id] = now - max(0.0, cooldown - 30.0)
