# browser_tools.py
from urllib.parse import urlparse
from playwright.async_api import Page

ALLOWED = {"library.example.edu", "portal.example.edu"}
ROLES = {"button", "link", "textbox", "combobox", "checkbox"}

class BrowserTools:
    def __init__(self, page: Page, max_actions: int = 25):
        self.page, self.left = page, max_actions

    def _spend(self):
        self.left -= 1
        if self.left < 0:
            raise RuntimeError("action budget exhausted")

    async def open(self, url: str) -> str:
        host = urlparse(url).hostname or ""
        if host not in ALLOWED:
            return f"error: {host} is not an allowed site"
        self._spend()
        await self.page.goto(url, wait_until="domcontentloaded")
        return await self.snapshot()

    async def snapshot(self) -> str:
        """Accessibility tree of the page (roles and names)."""
        tree = await self.page.locator("body").aria_snapshot()
        return tree[:6000]                  # bound the context

    async def fill(self, name: str, text: str) -> str:
        self._spend()
        await self.page.get_by_role("textbox", name=name) \
                       .fill(text)
        return "ok"

    async def click(self, role: str, name: str) -> str:
        if role not in ROLES:
            return f"error: unsupported role {role}"
        self._spend()
        await self.page.get_by_role(role, name=name).click()
        await self.page.wait_for_load_state("networkidle")
        return await self.snapshot()
