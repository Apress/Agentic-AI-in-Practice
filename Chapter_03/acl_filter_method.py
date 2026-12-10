def _acl_filter(self, user_groups: list[str]) -> dict:
    """Deny-by-default: only departments the caller's groups can
    see are ever queried."""
    allowed = ALLOWED_DEPARTMENTS_BY_GROUP.get_allowed(user_groups)
    if not allowed:
        raise PermissionError("No accessible knowledge-base scope")
    return {"department": {"$in": allowed}}
