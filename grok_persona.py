import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Optional
from dotenv import load_dotenv

import aiohttp
import discord
from redbot.core import Config, app_commands, commands
from redbot.core.data_manager import cog_data_path

load_dotenv()

XAI_CHAT_COMPLETIONS_URL = "https://api.x.ai/v1/chat/completions"
DEFAULT_MODEL = "grok-3-mini"
MAX_SCAN_PER_CHANNEL = 25000
MAX_USER_MESSAGES = 25000
MAX_EXAMPLE_CHARS = 25000
USER_MENTION_RE = re.compile(r"<@!?\d+>")


async def setup(bot: commands.Bot):
    await bot.add_cog(GrokPersona(bot))


class GrokPersona(commands.Cog):
    """Generate chat messages and replies using xAI Grok REST API via aiohttp.

    Prefix commands:
    - `[p]grokset status` — Show current model, API key state, and style file stats.
    - `[p]grokset key <api_key>` — Set the xAI API key.
    - `[p]grokset model <model>` — Set the model name.
    - `[p]grokset file <path>` — Set the active style file path.
    - `[p]grokset file create <user> [channel]` — Export plain-text messages (optional channel).
    - `[p]grokset clearfile` — Clear the configured style file path.

    Slash commands (Discord UI):
    `/mode`, `/generate [topic]`, `/respond` (plus @mention replies).
    """

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self.data_path: Path = cog_data_path(self)
        self.config = Config.get_conf(self, identifier=948271635, force_registration=True)
        self.config.register_global(
            api_key="",
            model=DEFAULT_MODEL,
            file_path="",
        )
        self._session: Optional[aiohttp.ClientSession] = None

    async def cog_unload(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=60)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def _get_api_key(self) -> str:
        key = os.getenv("grok_api_key", "").strip()
        if key:
            return key

        return (await self.config.api_key()).strip()

    @staticmethod
    def _clean_message_text(msg: discord.Message) -> Optional[str]:
        cleaned = USER_MENTION_RE.sub("", msg.content)
        cleaned = cleaned.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        if cleaned.lower().startswith("content:"):
            cleaned = cleaned[len("content:") :].strip()
        return cleaned or None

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
            "temperature": 0.9,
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
    async def _send_chunked(destination: Any, text: str, max_len: int = 1900):
        if len(text) <= max_len:
            await destination.send(text)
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

        for chunk in chunks:
            await destination.send(chunk)

    # ==================== Prefix Admin Commands ====================

    @commands.group(name="grokset")
    @commands.admin_or_permissions(administrator=True)
    async def grokset(self, ctx: commands.Context):
        """Configure Grok persona settings and plain-text style exports."""

    @grokset.command(name="status")
    async def grokset_status(self, ctx: commands.Context):
        """Show the active model, API key status, and style file info."""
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

        await ctx.send(
            f"API key configured: **{'yes' if has_key else 'no'}**\n"
            f"Model: `{model}`\n"
            f"Style file: {file_info}"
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
        """Export up to 25000 plain-text lines from @user (all readable channels or one channel)."""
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
            f"Saved **{len(lines)}** plain-text messages for **{target_user}** across "
            f"**{channels_scanned}** channels and set it as the active style file.\n"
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
            f"Model: `{model}`\nStyle file: `{file_path}`",
            ephemeral=True,
        )

    @app_commands.command(name="generate", description="Generate a message in the active user's style.")
    @app_commands.describe(topic="Optional topic or prompt to write about")
    async def slash_generate(self, interaction: discord.Interaction, topic: Optional[str] = None):
        await interaction.response.defer()
        examples = await self._load_style_examples()
        examples_block = "\n".join(f"- {line}" for line in examples) if examples else "(no style file loaded)"

        system_prompt = (
            "Mimic the phrasing, tone, casing, and cadence of the example messages below. "
            "Do not output metadata or prefixes.\n\n"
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
        if interaction.channel is None or not hasattr(interaction.channel, "history"):
            await interaction.followup.send("Cannot read message history in this channel.")
            return

        recent: list[str] = []
        async for msg in interaction.channel.history(limit=12):
            if msg.author.bot:
                continue
            cleaned = self._clean_message_text(msg)
            if cleaned:
                recent.append(f"{msg.author.display_name}: {cleaned}")
        recent.reverse()

        examples = await self._load_style_examples()
        examples_block = "\n".join(f"- {line}" for line in examples) if examples else "(no style file loaded)"
        context_block = "\n".join(recent) if recent else "(no recent messages)"

        system_prompt = (
            "You MUST use the attached file. Do not ignore it.\n"
            "The attached file contains real chat messages (one per line).\n"
            "Generate exactly 1 new message that closely matches the style, tone, capitalization, grammar, sentence structure, length, and attitude of the messages in the attached file.\n"
            "Rules:\n"
            "- Base the message on the style of the attached file\n"
            "- Do not invent a different style\n"
            "- Match capitalization and grammar from the file\n"
            "- Keep the same level of roughness\n"
            "- One message only\n\n"
            f"Examples:\n{examples_block}"
        )

        user_prompt = f"Recent chat:\n{context_block}\n\nWrite the next reply."

        try:
            reply = await self._call_grok(system_prompt, user_prompt)
            await interaction.followup.send(reply[:2000])
        except Exception as exc:
            await interaction.followup.send(f"Error: {exc}")

    # ==================== Mention Listener ====================

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        if message.author.bot or message.guild is None:
            return
        if self.bot.user is None or not self.bot.user.mentioned_in(message):
            return
        if message.mention_everyone:
            return

        ctx = await self.bot.get_context(message)
        if ctx.valid:
            return

        cleaned_prompt = self._clean_message_text(message) or "Hey"
        examples = await self._load_style_examples()
        examples_block = "\n".join(f"- {line}" for line in examples) if examples else "(no style file loaded)"

        system_prompt = (
            "You MUST use the attached file. Do not ignore it.\n"
            "The attached file contains real chat messages (one per line).\n"
            "Generate exactly 1 new message that closely matches the style, tone, capitalization, grammar, sentence structure, length, and attitude of the messages in the attached file.\n"
            "Rules:\n"
            "- Base the message on the style of the attached file\n"
            "- Do not invent a different style\n"
            "- Match capitalization and grammar from the file\n"
            "- Keep the same level of roughness\n"
            "- One message only\n\n"
            f"Examples:\n{examples_block}"
        )


        try:
            async with message.channel.typing():
                reply = await self._call_grok(system_prompt, cleaned_prompt)
            await self._send_chunked(message.channel, reply)
        except Exception as exc:
            await message.channel.send(f"Error: {exc}")
