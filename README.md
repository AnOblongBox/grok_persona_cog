# GrokPersona (Red-DiscordBot Cog)

Generate Discord messages, contextual replies, @mention responses, and occasional random channel replies using the xAI Grok Chat Completions API, styled after plain-text or JSON message exports.

## Dependencies

### Python / Red-DiscordBot
- **Python:** 3.11+
- **Red-DiscordBot:** 3.5+ (`redbot.core`, `redbot.core.data_manager`)
- **discord.py:** Bundled with Red-DiscordBot (`discord`, `app_commands`)
- **aiohttp:** Async HTTP client (bundled with Red-DiscordBot; installed automatically if missing)

### Standard Library (no install required)
- `asyncio`, `json`, `os`, `random`, `re`, `time`, `pathlib`, `typing`

### External / Bot Requirements
- **xAI API key:** Configured via `[p]grokset key <api_key>` or the `XAI_API_KEY` environment variable.
- **Discord Gateway Intents:** Message Content intent enabled in the Discord Developer Portal and Red config so `on_message` can read chat messages and context.
- **Channel permissions (for exports & random replies):** `View Channel` (`read_messages`) and `Read Message History`.

## Installation

1. Copy `grok_persona.py` (and `info.json` if you use one for Red Downloader) into your cog folder, e.g.:
   ```text
   /home/<user>/red-cogs/grok_persona/grok_persona.py
   ```
2. Load the cog in Discord:
   ```text
   [p]load grok_persona
   ```
3. Configure your xAI API key (the command attempts to delete your message after saving):
   ```text
   [p]grokset key <your_xai_api_key>
   ```

## Configuration & Commands

All `[p]grokset` commands require **Administrator** or Red admin permissions.

### Core Settings & Style Files

| Command | Description |
| --- | --- |
| `[p]grokset status` | Show API key state, active model, temperature (`0.65`), style file stats, and random reply settings. |
| `[p]grokset key <api_key>` | Save the xAI API key in Red `Config` (falls back to `XAI_API_KEY` env var). |
| `[p]grokset model <model>` | Set the xAI model name (default: `grok-3-mini`). |
| `[p]grokset file path <path>` | Point to an existing `.txt` or `.json` style file on disk. |
| `[p]grokset file create <user> [channel]` | Scan up to 25,000 messages per channel, deduplicate normalized lines, save `<user_id>_messages.txt`, and set it as active. |
| `[p]grokset clearfile` | Clear the active style file path. |

### Random Replies

| Command | Description |
| --- | --- |
| `[p]grokset random enable` | Enable random contextual replies in `on_message`. |
| `[p]grokset random disable` | Disable random contextual replies. |
| `[p]grokset random chance <0.0-1.0>` | Probability per eligible message (default: `0.03`). |
| `[p]grokset random cooldown <seconds>` | Minimum seconds between random replies per channel (default: `300`). |
| `[p]grokset random channel [channel]` | Toggle a channel allowlist entry, or omit `channel` to allow all readable text channels. |
