from .grok_persona import GrokPersona


async def setup(bot):
    cog = GrokPersona(bot)
    await bot.add_cog(cog)
