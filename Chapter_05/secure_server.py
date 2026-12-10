# secure_server.py
import time
from mcp.server.auth.middleware.auth_context import (
    get_access_token)
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP, Context

class UniversityTokenVerifier(TokenVerifier):
    async def verify_token(self, token: str
                           ) -> AccessToken | None:
        claims = await idp.introspect(token)    # or JWT verify
        if (not claims or not claims["active"]
                or claims["aud"] != RESOURCE_URL
                or claims["exp"] < time.time()):
            return None
        return AccessToken(token=token,
                           client_id=claims["client_id"],
                           scopes=claims["scope"].split(),
                           expires_at=claims["exp"],
                           subject=claims["sub"])

mcp = FastMCP(
    "library",
    token_verifier=UniversityTokenVerifier(),
    auth=AuthSettings(issuer_url=IDP_URL,
                      resource_server_url=RESOURCE_URL,
                      required_scopes=["library.read"]))

def require(scope: str) -> AccessToken:
    tok = get_access_token()          # token of this request
    if tok is None or scope not in tok.scopes:
        raise PermissionError(f"missing scope {scope}")
    return tok

@mcp.tool()
async def renew_loan(loan_id: str, ctx: Context) -> dict:
    """Renew a library loan for the authenticated student."""
    tok = require("library.write")          # per-tool scope
    return await loans.renew(loan_id, owner=tok.subject)
