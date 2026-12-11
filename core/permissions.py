"""Custom permission classes."""

from rest_framework import permissions

class IsOwner(permissions.BasePermission):
    """Only owners can access their objects."""
    def has_object_permission(self, request, view, obj):
        return obj.user == request.user

class IsOwnerOrReadOnly(permissions.BasePermission):
    """Owners can edit, others can read."""
    def has_object_permission(self, request, view, obj):
        if request.method in permissions.SAFE_METHODS:
            return True
        return obj.user == request.user

class IsAdminOrReadOnly(permissions.BasePermission):
    """Admin can edit, others can read."""
    def has_permission(self, request, view):
        if request.method in permissions.SAFE_METHODS:
            return True
        return request.user and request.user.is_staff

class IsAccountOwner(permissions.BasePermission):
    """The request's ``account_id`` must be the authenticated user's own account.

    Accounts are keyed on the Django user: the console sends ``account_id = str(user.pk)``.
    ``account_id`` is read from the query string and the body; when it is present and names
    any other account the request is refused (403), so one user can never read or start work
    on another user's videos. A missing ``account_id`` is left to the view (most return 400).
    """

    message = "account_id does not belong to the authenticated user"

    def has_permission(self, request, view):
        user = request.user
        if not (user and user.is_authenticated):
            return False
        mine = str(user.pk)
        for source in (request.query_params, request.data):
            value = source.get("account_id") if hasattr(source, "get") else None
            if value not in (None, "") and str(value) != mine:
                return False
        return True
