"""Role-based access control, enforced server-side on every action.

Roles: requester (raises issues), stakeholder (approves PRDs, resolves
requirement conflicts), engineer (approves PR/fix artifacts), admin
(config changes). Compliance-flagged config can never be changed through
this platform — by anyone — because BR-1 requires compliance-team approval
outside the platform; the refusal explains why.
"""

ROLES = ("requester", "stakeholder", "engineer", "admin")

PERMISSIONS = {
    "create_issue": ROLES,
    "message": ROLES,
    "approve_prd": ("stakeholder", "admin"),
    "resolve_conflict": ("stakeholder", "admin"),
    "approve_pr": ("engineer", "admin"),
    "change_config": ("admin",),
    "validate_resolution": ("requester", "stakeholder", "admin"),
    "feedback": ROLES,
    "reset_demo": ("admin", "requester", "stakeholder", "engineer"),
}


class PermissionDenied(Exception):
    pass


def check(role, action):
    if role not in ROLES:
        raise PermissionDenied("unknown role '%s'" % role)
    allowed = PERMISSIONS.get(action, ())
    if role not in allowed:
        raise PermissionDenied(
            "role '%s' cannot perform '%s' (allowed: %s)"
            % (role, action, ", ".join(allowed)))
