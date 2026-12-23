############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_forwarded_user.py: Service-key forwarded-user attribution
#     and ghost-account provisioning
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Per-user attribution of requests from a promoted service key.

A trusted first-party app (openwebui) holds a MindRouter API key promoted to
service status (``api_keys.is_service``, set only by an admin-approved
promotion — migration 045) and names the end user behind each request with an
email header. MindRouter attributes the request to that user — an existing
account, or a ghost account created on first sight.

The properties defended here are the ones whose absence would be a security
hole rather than a bug:

  * only a PROMOTED service key may name an end user — a plain key's owner is
    a person, and letting a person mint or attribute accounts under someone
    else's email is the takeover the SSO linking rules prevent
  * a ghost is unclassified and never stamped as a direct login, so the
    person's first real sign-in settles its group and audience
  * the ghost path never adopts an account an identity provider has claimed
  * a malformed or absent email header falls back to the key's owner, not an
    error

The header-parsing logic is pure and executed for real; the ghost-creation
and auth-wiring rules are checked by source inspection because importing the
route/crud chain is forbidden at test-module level (see MEMORY.md "Import
Chain Gotcha").
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

_APP = Path(__file__).resolve().parents[2]


def _load_module():
    """Load forwarded_user.py with stubbed settings/logging (no DB chain)."""
    saved = {k: sys.modules.get(k) for k in
             ("backend", "backend.app", "backend.app.logging_config",
              "backend.app.settings")}
    sys.modules["backend"] = MagicMock()
    sys.modules["backend.app"] = MagicMock()
    sys.modules["backend.app.logging_config"] = MagicMock(
        get_logger=MagicMock(return_value=MagicMock())
    )
    sys.modules["backend.app.settings"] = MagicMock(
        get_settings=MagicMock(return_value=SimpleNamespace(
            azure_ad_default_group="other",
        ))
    )
    try:
        spec = importlib.util.spec_from_file_location(
            "forwarded_user_under_test", _APP / "security" / "forwarded_user.py",
            submodule_search_locations=[],
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


fu = _load_module()


class TestEmailHeaderParsing:
    def test_valid_email_is_returned_lowercased(self):
        headers = {"X-OpenWebUI-User-Email": "Alice@UIdaho.EDU"}
        assert fu.get_forwarded_email(headers) == "alice@uidaho.edu"

    def test_missing_header_is_none(self):
        assert fu.get_forwarded_email({}) is None

    def test_email_without_at_is_none(self):
        headers = {"X-OpenWebUI-User-Email": "not-an-email"}
        assert fu.get_forwarded_email(headers) is None

    def test_oversized_email_is_none(self):
        headers = {"X-OpenWebUI-User-Email": "a" * 300 + "@x.edu"}
        assert fu.get_forwarded_email(headers) is None

    def test_blank_header_is_none(self):
        headers = {"X-OpenWebUI-User-Email": "   "}
        assert fu.get_forwarded_email(headers) is None

    def test_custom_header_name(self):
        headers = {"X-Custom-User": "bob@example.edu"}
        assert fu.get_forwarded_email(headers, "X-Custom-User") == "bob@example.edu"


class TestEmailDomainAllowlist:
    """Domain suffixes match the domain and every subdomain, on a dot
    boundary. The montana.edu shape is the deployment case: one suffix
    must cover student.montana.edu and msu.montana.edu."""

    def test_exact_domain_matches(self):
        assert fu.email_domain_allowed("a@montana.edu", ["montana.edu"])

    def test_subdomains_match(self):
        assert fu.email_domain_allowed("a@student.montana.edu", ["montana.edu"])
        assert fu.email_domain_allowed("a@msu.montana.edu", ["montana.edu"])
        assert fu.email_domain_allowed("a@deep.student.montana.edu", ["montana.edu"])

    def test_suffix_must_be_on_a_dot_boundary(self):
        assert not fu.email_domain_allowed("a@notmontana.edu", ["montana.edu"])
        assert not fu.email_domain_allowed("a@montana.edu.evil.example", ["montana.edu"])
        assert not fu.email_domain_allowed("a@montanaedu", ["montana.edu"])

    def test_other_domain_refused(self):
        assert not fu.email_domain_allowed("a@gmail.com", ["montana.edu"])
        assert not fu.email_domain_allowed("a@uidaho.edu", ["montana.edu"])

    def test_multiple_suffixes(self):
        allowed = ["montana.edu", "uidaho.edu"]
        assert fu.email_domain_allowed("a@msu.montana.edu", allowed)
        assert fu.email_domain_allowed("a@uidaho.edu", allowed)
        assert not fu.email_domain_allowed("a@evil.example", allowed)

    def test_empty_allowlist_allows_everything(self):
        assert fu.email_domain_allowed("a@anything.example", [])
        assert fu.email_domain_allowed("a@anything.example", ())

    def test_case_insensitive(self):
        assert fu.email_domain_allowed("A@Student.MONTANA.EDU", ["Montana.EDU"])


class TestIpAllowlist:
    def test_cidr_match_and_miss(self):
        assert fu.ip_in_allowlist("10.20.1.5", ["10.20.0.0/16"])
        assert not fu.ip_in_allowlist("10.21.1.5", ["10.20.0.0/16"])
        assert not fu.ip_in_allowlist("172.16.0.1", ["10.20.0.0/16"])

    def test_bare_ip_is_a_host_route(self):
        assert fu.ip_in_allowlist("172.16.0.5", ["172.16.0.5"])
        assert not fu.ip_in_allowlist("172.16.0.6", ["172.16.0.5"])

    def test_ipv6(self):
        assert fu.ip_in_allowlist("2001:db8::1", ["2001:db8::/32"])
        assert fu.ip_in_allowlist("2001:db8::1", ["2001:db8::1"])
        assert not fu.ip_in_allowlist("2001:db9::1", ["2001:db8::/32"])
        # An IPv4 address must never match an IPv6 network (and vice versa).
        assert not fu.ip_in_allowlist("10.0.0.1", ["2001:db8::/32"])

    def test_empty_allowlist_allows_everything(self):
        assert fu.ip_in_allowlist("203.0.113.9", [])
        assert fu.ip_in_allowlist(None, [])

    def test_missing_or_malformed_ip_never_matches_a_set_list(self):
        assert not fu.ip_in_allowlist(None, ["10.0.0.0/8"])
        assert not fu.ip_in_allowlist("", ["10.0.0.0/8"])
        assert not fu.ip_in_allowlist("not-an-ip", ["10.0.0.0/8"])

    def test_malformed_entry_is_skipped_not_fatal(self):
        # A typo in one range must not disable the rest of the list.
        assert fu.ip_in_allowlist("10.0.0.1", ["garbage", "10.0.0.0/8"])
        assert not fu.ip_in_allowlist("11.0.0.1", ["garbage", "10.0.0.0/8"])
        assert not fu.ip_in_allowlist("10.0.0.1", ["garbage"])


class TestParseCsv:
    def test_none_and_empty(self):
        assert fu.parse_csv(None) == ()
        assert fu.parse_csv("") == ()
        assert fu.parse_csv("   ") == ()

    def test_normalizes_entries(self):
        assert fu.parse_csv(" Montana.EDU ,  student.montana.edu,,") == (
            "montana.edu", "student.montana.edu",
        )


class TestGhostCreationSource:
    """The ghost-creation rules, checked by source inspection."""

    def _src(self):
        return (_APP / "security" / "forwarded_user.py").read_text()

    def test_ghost_is_marked_unclassified(self):
        src = self._src()
        assert "user.group_classified = False" in src

    def test_ghost_is_not_a_direct_login(self):
        """last_direct_login_at must stay NULL: a ghost exists only because
        the app forwarded a query, not because the person signed in to
        MindRouter. Stamping it would put the account in the 'direct' email
        audience (migration 088)."""
        src = self._src()
        # The ghost-creation path must NOT set last_direct_login_at.
        ghost_part = src.split("_create_ghost_user")[1]
        assert "last_direct_login_at" not in ghost_part

    def test_ghost_seeds_quota_from_group(self):
        src = self._src()
        assert "create_quota" in src
        assert "rpm_limit=group.rpm_limit" in src

    def test_existing_account_is_used_as_is(self):
        """An email match never touches the account's group, identity, or
        classification — the forwarded email only attributes traffic."""
        src = self._src()
        i = src.index("async def resolve_forwarded_user")
        block = src[i:src.index("async def _create_ghost_user")]
        assert "return existing, False" in block

    def test_race_is_retried(self):
        """users.email and users.username are UNIQUE and ghost creation is a
        read-then-insert with no lock; two simultaneous first-queries must not
        500."""
        src = self._src()
        assert "IntegrityError" in src
        assert "db.rollback()" in src

    def test_default_group_missing_is_refused_cleanly(self):
        src = self._src()
        assert "forwarded_user_default_group_missing" in src


class TestServiceKeyGate:
    """The promotion gate, checked by source inspection (importing auth.py
    pulls the DB chain)."""

    def _auth_src(self):
        return (_APP / "api" / "auth.py").read_text()

    def test_only_service_keys_are_attributed(self):
        """A plain key's owner is a person; attributing its traffic to
        arbitrary emails is the takeover this gate prevents."""
        src = self._auth_src()
        # The gate is the runtime check, not the docstring mention.
        i = src.index('getattr(api_key, "is_service", False)')
        block = src[i:i + 200]
        # The gate returns early for non-service keys.
        assert "return user, api_key" in block

    def test_missing_email_falls_back_to_key_owner(self):
        """A service key with no forwarded identity behaves as before."""
        src = self._auth_src()
        # The bare-header read happens after the signed-assertion check; find
        # the call site, not the import.
        i = src.index("email = get_forwarded_email(request.headers)")
        block = src[i:i + 400]
        assert "return user, api_key" in block

    def test_forwarded_user_is_resolved_and_returned(self):
        src = self._auth_src()
        assert "resolve_forwarded_user" in src
        assert "forwarded_user_attributed" in src

    def test_inactive_forwarded_user_is_refused(self):
        src = self._auth_src()
        assert "Account is inactive" in src

    def test_resolve_failure_is_a_401(self):
        src = self._auth_src()
        i = src.index("forwarded_user_resolve_failed")
        block = src[i:i + 400]
        assert "401" in block or "HTTP_401_UNAUTHORIZED" in block


class TestGhostToggleIsTheAttributionSwitch:
    """The ghost toggle (``api_keys.allow_ghost_creation``) is the whole
    forwarded-user attribution control for a service key: ON reads the email
    header and attributes to that user (minting a ghost for an unseen email);
    OFF ignores the header and the request lands on the key's owner. The
    signed-identity header (a per-key assertion secret + HMAC) was removed —
    the promotion gate plus this toggle is the control for a trusted app."""

    def _fu_src(self):
        return (_APP / "security" / "forwarded_user.py").read_text()

    def _auth_src(self):
        return (_APP / "api" / "auth.py").read_text()

    # -- the toggle is the switch ----------------------------------------

    def test_auth_gates_attribution_on_the_toggle(self):
        """With the toggle OFF, auth.py returns the key's owner BEFORE reading
        the email header — the header is ignored entirely."""
        src = self._auth_src()
        i = src.index('if not bool(getattr(api_key, "allow_ghost_creation", False)):')
        block = src[i:i + 200]
        # The toggle-off path returns early, before get_forwarded_email.
        assert "return user, api_key" in block
        assert block.index("return user, api_key") < block.index("get_forwarded_email") \
            if "get_forwarded_email" in block else True

    def test_auth_reads_the_bare_header_when_the_toggle_is_on(self):
        """With the toggle ON, the email header is read and the request is
        attributed to that user."""
        src = self._auth_src()
        assert "get_forwarded_email(request.headers)" in src
        assert "resolve_forwarded_user" in src

    def test_auth_mints_a_ghost_when_the_toggle_is_on(self):
        """Attribution ON means ghost creation is part of the same switch: an
        unseen email mints a ghost (allow_ghost=True is passed)."""
        src = self._auth_src()
        assert "allow_ghost=True" in src

    def test_no_signed_assertion_path_remains(self):
        """The signed-identity machinery is gone: no signature verification,
        no assertion secret, no signed-header constants."""
        src = self._auth_src()
        assert "verify_signed_assertion" not in src
        assert "assertion_secret_hash" not in src
        assert "ForwardedUserError" not in src
        fu_src = self._fu_src()
        assert "sign_assertion" not in fu_src
        assert "verify_signed_assertion" not in fu_src
        assert "SIGNED_EMAIL_HEADER" not in fu_src
        assert "SIGNED_SIGNATURE_HEADER" not in fu_src
        assert "generate_assertion_secret" not in fu_src
        assert "hash_assertion_secret" not in fu_src

    def test_resolve_still_takes_allow_ghost(self):
        """resolve_forwarded_user keeps its toggle parameter (the ghost path
        inside it is unchanged)."""
        src = self._fu_src()
        i = src.index("async def resolve_forwarded_user")
        sig = src[i:src.index(")", i)]
        assert "allow_ghost" in sig
        assert "allow_ghost: bool = False" in sig

    def test_unseen_email_refused_when_resolver_toggle_off(self):
        """The resolver still refuses an unseen email when allow_ghost is
        False (defence in depth — auth.py now always passes True)."""
        src = self._fu_src()
        i = src.index("if not allow_ghost:")
        block = src[i:i + 300]
        assert "return None, False" in block


class TestAttributionAllowlists:
    """Per-key source-IP and email-domain allowlists (migration 097),
    checked by source inspection like the gate above."""

    def _auth_src(self):
        return (_APP / "api" / "auth.py").read_text()

    def test_ip_check_runs_before_the_header_is_read(self):
        """A request from outside the key's CIDRs is refused before the
        forwarded email is even looked at."""
        src = self._auth_src()
        i = src.index("ip_in_allowlist(get_client_ip(request)")
        block = src[i:i + 600]
        assert "HTTP_403_FORBIDDEN" in block
        assert "email = get_forwarded_email(request.headers)" not in src[:i]

    def test_ip_check_uses_the_proxy_aware_client_ip(self):
        """get_client_ip (last X-Forwarded-For hop) is the only IP the
        bundled nginx cannot be made to lie about; request.client.host
        would be the proxy for every caller."""
        src = self._auth_src()
        assert "from backend.app.core.client_ip import get_client_ip" in src
        assert "ip_in_allowlist(get_client_ip(request)" in src

    def test_domain_check_runs_before_resolution(self):
        """An out-of-list email is refused before any account lookup or
        ghost minting can happen."""
        src = self._auth_src()
        i = src.index("email_domain_allowed(email, allowed_domains)")
        block = src[i:i + 700]
        assert "HTTP_403_FORBIDDEN" in block
        # The check is before the resolve call site (the import above it
        # is not a call), and its 403 precedes the resolve in the block.
        assert src.index("forwarded_user, created = await resolve_forwarded_user") > i
        assert block.index("HTTP_403_FORBIDDEN") < block.index("resolve_forwarded_user") \
            if "resolve_forwarded_user" in block else True

    def test_allowlist_fields_read_from_the_key(self):
        src = self._auth_src()
        assert 'getattr(api_key, "forwarded_allowed_ips"' in src
        assert 'getattr(api_key, "forwarded_allowed_domains"' in src

    def test_both_allowlists_are_mandatory_while_the_toggle_is_on(self):
        """Attribution is impersonation, so an unset allowlist must fail
        closed: auth.py refuses 403 when either parsed list is empty,
        before any header is read. An opt-in list would hand the header
        back to anyone holding the key."""
        src = self._auth_src()
        i = src.index('if not bool(getattr(api_key, "allow_ghost_creation", False)):')
        block = src[i:i + 1600]
        assert "if not allowed_ips or not allowed_domains:" in block
        assert "HTTP_403_FORBIDDEN" in block
        # The mandatory check precedes both the IP check and the header read.
        assert block.index("if not allowed_ips or not allowed_domains:") \
            < block.index("ip_in_allowlist(get_client_ip(request)")
        assert "email = get_forwarded_email(request.headers)" not in block[:block.index("if not allowed_ips or not allowed_domains:")]
        # The IP check is unconditional once presence is established.
        assert "if allowed_ips and not ip_in_allowlist" not in src

    def test_approval_refuses_a_toggle_on_key_missing_allowlists(self):
        """The bad state is prevented, not just refused at runtime: the
        approve handler redirects with an error and never calls
        review_service_key_request when the toggle is on and either
        field is blank."""
        src = (_APP / "dashboard" / "routes.py").read_text()
        i = src.index("async def approve_service_key_request")
        block = src[i:i + 2600]
        assert 'if allow_ghost_creation == "on" and (' in block
        assert "not forwarded_allowed_ips.strip() or not forwarded_allowed_domains.strip()" in block
        assert block.index("not forwarded_allowed_ips.strip()") \
            < block.index("await crud.review_service_key_request(")

    def test_allowlist_helpers_fail_open_only_at_the_pure_function_level(self):
        """The helpers return True for an empty list (pure-function
        contract); the fail-closed guarantee lives in auth.py's presence
        check, which is what this class pins above."""
        assert fu.ip_in_allowlist("203.0.113.9", []) is True
        assert fu.email_domain_allowed("a@anything.example", []) is True

    def test_crud_persists_allowlists_at_approval(self):
        src = (_APP / "db" / "crud.py").read_text()
        i = src.index("async def review_service_key_request")
        block = src[i:i + 2600]
        assert "forwarded_allowed_ips" in block
        assert "forwarded_allowed_domains" in block
        assert "key.forwarded_allowed_ips" in block
        assert "key.forwarded_allowed_domains" in block

    def test_approve_form_carries_the_allowlists(self):
        form = (_APP / "dashboard" / "templates" / "admin" / "requests.html").read_text()
        assert 'name="forwarded_allowed_ips"' in form
        assert 'name="forwarded_allowed_domains"' in form
        handler = (_APP / "dashboard" / "routes.py").read_text()
        assert "forwarded_allowed_ips: str = Form" in handler
        assert "forwarded_allowed_domains: str = Form" in handler

    def test_allowlist_migration_exists_and_is_chained(self):
        """Migration 097 adds both columns and chains to 096."""
        mig = (_APP / "db" / "migrations" / "versions"
               / "20261222_000000_097_add_forwarded_user_allowlists.py").read_text()
        import re
        assert re.search(r'^revision = "097"', mig, re.M)
        assert re.search(r'^down_revision = "096"', mig, re.M)
        assert "forwarded_allowed_ips" in mig
        assert "forwarded_allowed_domains" in mig


class TestGhostToggleMigration:
    def test_ghost_toggle_migration_exists_and_is_chained(self):
        """Migration 096 adds api_keys.allow_ghost_creation and chains to 095."""
        mig = (_APP / "db" / "migrations" / "versions"
               / "20261220_000003_096_add_service_key_ghost_toggle.py").read_text()
        import re
        assert re.search(r'^revision = "096"', mig, re.M)
        assert re.search(r'^down_revision = "095"', mig, re.M)
        assert "allow_ghost_creation" in mig
        assert "assertion_secret_hash" not in mig

    def test_no_app_auth_mode_migration(self):
        """The abandoned apps.app_auth_mode column is never created."""
        versions = _APP / "db" / "migrations" / "versions"
        for f in versions.glob("*.py"):
            assert "app_auth_mode" not in f.read_text(), f.name
