"""install.sh without questions: sign-in providers and groups from the answers
file, on a first install and with --sso on a running one.

The same pretend host as in test_installer.py. What the installer asks about
sign-in at a terminal is in test_installer_dialog.py.
"""

import hashlib
import json
import re
import shutil
import subprocess

import pytest

from backend.app.tests.unit.installer_host import HOST, REPO, VERSION, Host, next_version, shell
from backend.app.tests.unit.test_bootstrap_groups import FRESH_GROUPS

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("openssl") is None,
                                reason="needs git and openssl")

INSTALLER = (REPO / "install.sh").read_text()
TENANT, CLIENT = "11111111-2222-3333-4444-555555555555", "aaaaaaaa-2222-3333-4444-555555555555"
FACULTY, STAFF = "9f1c2d3e-0000-1111-2222-333344445555", "9f1c2d3e-0000-1111-2222-333344446666"
SECRET = "q~8Q$HOME #not-a-comment_x"   # all that .env could get wrong
ENTRA = {"MR_INSTALL_SSO": "entra", "MR_INSTALL_ENTRA_TENANT_ID": TENANT.upper(), "MR_INSTALL_ENTRA_CLIENT_ID": CLIENT,
         "MR_INSTALL_ENTRA_CLIENT_SECRET": f'"{SECRET}"'}
RULES = {"MR_INSTALL_GROUPS": "both", "MR_INSTALL_GROUP_RULES": f"{FACULTY.upper()}=faculty {STAFF}=staff"}
GOOGLE = {"MR_INSTALL_SSO": "google", "MR_INSTALL_GOOGLE_CLIENT_ID": "1234-x.apps.googleusercontent.com",
          "MR_INSTALL_GOOGLE_CLIENT_SECRET": f'"{SECRET}"', "MR_INSTALL_GOOGLE_DOMAIN": "@Our-Site.edu"}
ISSUER = "https://sign-in.other-site.edu/realms/main"
OIDC = {"MR_INSTALL_SSO": "oidc", "MR_INSTALL_OIDC_ISSUER": ISSUER + "/.well-known/openid-configuration",
        "MR_INSTALL_OIDC_CLIENT_ID": "cilogon:/client_id/12", "MR_INSTALL_OIDC_CLIENT_SECRET": f'"{SECRET}"'}
METADATA = "https://idp.other-site.edu/idp/metadata"
SAML = {"MR_INSTALL_SSO": "saml", "MR_INSTALL_SAML_METADATA_URL": METADATA}
PAGES = {
    ISSUER + "/.well-known/openid-configuration":
        '{"issuer":"x",\n "authorization_endpoint" : "https:\\/\\/Sign-in.other-site.edu/auth", "token_endpoint":"y"}',
    "https://elsewhere.other-site.edu/.well-known/openid-configuration":
        '{"authorization_endpoint":"https://login.third-site.edu/auth"}',
    "https://no-provider.other-site.edu/.well-known/openid-configuration": 404,
    METADATA: '<?xml version="1.0"?>\n<md:EntityDescriptor\n  entityID="x"><md:IDPSSODescriptor/></md:EntityDescriptor>',
    "https://fed.other-site.edu/metadata": '<EntitiesDescriptor><EntityDescriptor entityID="a"><IDPSSODescriptor/></EntityDescriptor>'
                                           '<EntityDescriptor entityID="b"/></EntitiesDescriptor>',
    "https://page.other-site.edu/metadata": "<html>Not found</html>",
}


@pytest.fixture
def host(tmp_path):
    host = Host(tmp_path)
    host.state["pages"] = PAGES
    host.save()
    return host


@pytest.fixture(scope="module")
def _untouched(tmp_path_factory):
    host = Host(tmp_path_factory.mktemp("refused"))
    host.state["pages"] = PAGES
    host.save()
    return host


@pytest.fixture(scope="module")
def _installed(tmp_path_factory):
    host = Host(tmp_path_factory.mktemp("running"))
    host.state["pages"] = PAGES
    host.save()
    host.write_answers(**ENTRA)
    host.install()
    saved = tmp_path_factory.mktemp("saved") / "copy"
    shutil.copytree(host.tmp, saved, symlinks=True)
    return host, saved


@pytest.fixture
def running(_installed):
    """A running install with Entra, shared and put back after each test."""
    host, saved = _installed
    host.load()
    host.log_file.unlink()
    yield host
    shutil.rmtree(host.tmp)
    shutil.copytree(saved, host.tmp, symlinks=True)


def _sso(host, *args, **answers):
    """./install.sh --sso with only these answers."""
    host.write_answers(MR_INSTALL_HOSTNAME=None, MR_INSTALL_DATA_DIR=None, MR_INSTALL_LIBREOFFICE=None, **answers)
    return host.run("--sso", *args)


def _changes(host):
    return [c for c in host.compose_calls() if c.startswith(("up", "restart", "build", "stop", "run"))]


def _saved_groups(host):
    return [c.split("bootstrap groups ")[1] for c in host.compose_calls() if "bootstrap groups --" in c]


def _traces(host, result):
    """Everywhere a secret could have been left, but for .env."""
    return (result.stdout + result.stderr + host.log_file.read_text()
            + "".join((host.repo / name).read_text() for name in (".install.log", ".install-state")))


# --- a first install ---------------------------------------------------------------------

@pytest.mark.parametrize("answers,written,leads_to", [
    (ENTRA, {"AZURE_AD_TENANT_ID": TENANT, "AZURE_AD_CLIENT_ID": CLIENT, "AZURE_AD_CLIENT_SECRET": f"'{SECRET}'",
             "AZURE_AD_REDIRECT_URI": f"https://{HOST}/login/azure/authorized"}, "Microsoft Entra"),
    (GOOGLE, {"GOOGLE_SSO_CLIENT_ID": "1234-x.apps.googleusercontent.com", "GOOGLE_SSO_CLIENT_SECRET": f"'{SECRET}'",
              "GOOGLE_SSO_HOSTED_DOMAIN": "our-site.edu"}, "Google Workspace"),
    ({**GOOGLE, "MR_INSTALL_GOOGLE_DOMAIN": "anyone"}, {"GOOGLE_SSO_HOSTED_DOMAIN": ""}, "Google Workspace"),
    (OIDC, {"OIDC_SSO_ISSUER": ISSUER, "OIDC_SSO_CLIENT_ID": "cilogon:/client_id/12",
            "OIDC_SSO_CLIENT_SECRET": f"'{SECRET}'"}, "OpenID Connect"),
    (SAML, {"SAML_IDP_METADATA_URL": METADATA, "SAML_SP_ENTITY_ID": f"https://{HOST}/saml/metadata"}, "SAML 2.0"),
], ids=["entra", "google", "google-anyone", "oidc", "saml"])
def test_a_provider_from_the_answers_is_set_up(host, answers, written, leads_to):
    host.write_answers(**answers, MR_INSTALL_ADMIN_EMAIL="Me@our-site.edu")
    result = host.install("--json")
    env = host.env_values()
    assert {key: env[key] for key in written} == written
    summary = json.loads(result.stdout)
    assert summary["sso"] == [answers["MR_INSTALL_SSO"]] and summary["status"] == "ok"
    assert summary.get("groups") == ("mindrouter" if answers is ENTRA else None)
    assert f"leads to {leads_to}" in result.stderr
    assert SECRET not in _traces(host, result) and "not-a-comment" not in _traces(host, result)
    assert any("--email me@our-site.edu" in c for c in host.compose_calls())
    assert _saved_groups(host) == []


def test_microsoft_gets_the_secret_on_standard_input(host):
    host.write_answers(**ENTRA)
    result = host.install()
    call = next(c for c in host.calls() if c.get("secret_sha256"))
    assert call["secret_sha256"] == hashlib.sha256(SECRET.encode()).hexdigest()
    assert f"client_id={CLIENT}" in call["curl"] and "client_secret@-" in call["curl"]
    assert "eyJ0" not in _traces(host, result)  # the token is thrown away


def test_a_secret_from_the_environment_goes_no_further(host):
    """The stand-ins for docker and curl refuse to run with a secret answer around."""
    host.write_answers(**{**ENTRA, "MR_INSTALL_ENTRA_CLIENT_SECRET": None})
    host.install(env={"MR_INSTALL_ENTRA_CLIENT_SECRET": SECRET})
    assert host.env_values()["AZURE_AD_CLIENT_SECRET"] == f"'{SECRET}'"


def test_the_rules_are_saved_before_anybody_can_sign_in(host):
    host.write_answers(**ENTRA, **RULES)
    result = host.install("--json")
    assert _saved_groups(host) == [f"--decided-by both --rule {FACULTY}=faculty --rule {STAFF}=staff"]
    saved = host.index("run --rm --no-deps -T app python -m backend.app.bootstrap groups")
    assert host.index("run --rm --no-deps -T app python -m backend.app.bootstrap admin") < saved
    assert saved < host.compose_calls().index("up -d")
    assert json.loads(result.stdout)["groups"] == "both"
    assert "PENDING" not in (host.repo / ".install-state").read_text()


def test_rules_that_were_not_saved_are_saved_by_the_next_run(host):
    host.state["fail"] = {"run --rm --no-deps -T app python -m backend.app.bootstrap groups": 1}
    host.save()
    host.write_answers(**ENTRA, **RULES, MR_INSTALL_ADMIN_EMAIL="me@our-site.edu")
    first = host.run()
    assert first.returncode == 1 and "the rules for groups were not saved" in first.stderr
    assert "up -d" not in host.compose_calls()  # nobody can sign in yet
    state = host.state_values()
    assert state["RESUME"] == "install" and state["PENDING_GROUPS"] == "both"
    assert state["PENDING_ADMIN_EMAIL"] == "me@our-site.edu"
    host.write_answers()
    second = host.install()
    assert "Carrying on with the install" in second.stdout
    assert host.state["groups"]["rules"] == [f"{FACULTY}=faculty", f"{STAFF}=staff"]
    assert "leads to Microsoft Entra" in second.stdout and "Groups:         Entra rules, with exceptions (2 rules)" in second.stdout
    assert "PENDING" not in (host.repo / ".install-state").read_text()


@pytest.mark.parametrize("args", [(), ("--sso",)])
def test_sign_in_survives_a_failed_build(host, args):
    """--sso carries on with an unfinished install, too."""
    host.state["fail"] = {"build": 1}
    host.save()
    host.write_answers(**ENTRA, **RULES, MR_INSTALL_ADMIN_EMAIL="me@our-site.edu")
    assert host.run("--sso").returncode == 1
    host.write_answers()
    assert "Carrying on with the install" in host.install(*args).stdout
    assert host.env_values()["AZURE_AD_CLIENT_SECRET"] == f"'{SECRET}'"
    assert host.state["groups"]["decided_by"] == "both"
    assert any("--email me@our-site.edu" in c for c in host.compose_calls())


@pytest.mark.parametrize("answers,name,said", [
    ({**ENTRA, "MR_INSTALL_SSO": "okta"}, "SSO", "'okta' is not one of these: entra google oidc saml"),
    ({**ENTRA, "MR_INSTALL_ENTRA_TENANT_ID": None}, "ENTRA_TENANT_ID", "is missing"),
    ({**ENTRA, "MR_INSTALL_ENTRA_CLIENT_ID": ""}, "ENTRA_CLIENT_ID", "is missing"),
    ({**ENTRA, "MR_INSTALL_ENTRA_CLIENT_SECRET": None}, "ENTRA_CLIENT_SECRET", "is missing"),
    ({**ENTRA, "MR_INSTALL_ENTRA_TENANT_ID": "common"}, "ENTRA_TENANT_ID", "people from everywhere"),
    ({**ENTRA, "MR_INSTALL_ENTRA_TENANT_ID": "our-site"}, "ENTRA_TENANT_ID", "That is not an ID"),
    ({**ENTRA, "MR_INSTALL_ENTRA_CLIENT_ID": TENANT}, "ENTRA_CLIENT_ID", "the directory (tenant) ID"),
    ({**ENTRA, "MR_INSTALL_ENTRA_CLIENT_SECRET": CLIENT}, "ENTRA_CLIENT_SECRET", 'the "Secret ID"'),
    ({**ENTRA, "MR_INSTALL_ENTRA_CLIENT_SECRET": "it's"}, "ENTRA_CLIENT_SECRET", "a single quote or a backslash"),
    ({**GOOGLE, "MR_INSTALL_GOOGLE_CLIENT_ID": "1234"}, "GOOGLE_CLIENT_ID", "ends in .apps.googleusercontent.com"),
    ({**GOOGLE, "MR_INSTALL_GOOGLE_CLIENT_SECRET": "****abcd"}, "GOOGLE_CLIENT_SECRET", "only a part"),
    ({**GOOGLE, "MR_INSTALL_GOOGLE_DOMAIN": None}, "GOOGLE_DOMAIN", 'the word "anyone"'),
    ({**GOOGLE, "MR_INSTALL_GOOGLE_DOMAIN": "10.1.2.3"}, "GOOGLE_DOMAIN", 'the word "anyone"'),
    ({**GOOGLE, "MR_INSTALL_HOSTNAME": "10.1.2.3"}, "SSO", "does not accept an IP address"),
    ({**OIDC, "MR_INSTALL_OIDC_ISSUER": "http://sign-in.other-site.edu"}, "OIDC_ISSUER", "start with https://"),
    ({**OIDC, "MR_INSTALL_OIDC_ISSUER": "https://no-provider.other-site.edu"}, "OIDC_ISSUER", "no OpenID Connect provider"),
    ({**OIDC, "MR_INSTALL_OIDC_ISSUER": "https://elsewhere.other-site.edu/"}, "OIDC_ISSUER", "https://login.third-site.edu/auth"),
    ({**OIDC, "MR_INSTALL_OIDC_CLIENT_ID": None}, "OIDC_CLIENT_ID", "is missing"),
    ({**SAML, "MR_INSTALL_SAML_METADATA_URL": None}, "SAML_METADATA_URL", "is missing"),
    ({**SAML, "MR_INSTALL_SAML_METADATA_URL": "https://fed.other-site.edu/metadata"}, "SAML_METADATA_URL", "is for 2 servers"),
    ({**SAML, "MR_INSTALL_SAML_METADATA_URL": "https://page.other-site.edu/metadata"}, "SAML_METADATA_URL", "no metadata"),
    ({**ENTRA, "MR_INSTALL_ADMIN_EMAIL": "me"}, "ADMIN_EMAIL", "not an email address"),
    ({"MR_INSTALL_ADMIN_EMAIL": "m e@our-site.edu"}, "ADMIN_EMAIL", "no spaces"),
    ({**ENTRA, "MR_INSTALL_GROUPS": "students"}, "GROUPS", "is not one of these: mindrouter both entra"),
    ({**ENTRA, "MR_INSTALL_GROUPS": "entra"}, "GROUP_RULES", "needs at least one rule"),
    ({**ENTRA, **RULES, "MR_INSTALL_GROUPS": None}, "GROUP_RULES", "needs MR_INSTALL_GROUPS=both"),
    ({**GOOGLE, **RULES}, "GROUPS", "needs sign-in with Microsoft Entra"),
    ({**RULES, "MR_INSTALL_SSO": "none"}, "GROUPS", "needs sign-in with Microsoft Entra"),
    ({**ENTRA, **RULES, "MR_INSTALL_GROUP_RULES": f"{FACULTY}=deans"}, "GROUP_RULES", "'deans' is not one of these: students staff"),
    ({**ENTRA, **RULES, "MR_INSTALL_GROUP_RULES": "faculty"}, "GROUP_RULES", "That is not an ID"),
    ({**ENTRA, **RULES, "MR_INSTALL_GROUP_RULES": "=faculty"}, "GROUP_RULES", "That is not an ID"),
    ({**ENTRA, **RULES, "MR_INSTALL_GROUP_RULES": f"{CLIENT}=faculty"}, "GROUP_RULES", "the application (client) ID"),
    ({**ENTRA, **RULES, "MR_INSTALL_GROUP_RULES": f"{STAFF}=faculty {STAFF}=staff"}, "GROUP_RULES", "a rule for this Entra group already"),
    ({**ENTRA, **RULES, "MR_INSTALL_GROUP_RULES": " ".join(f"{STAFF[:-2]}{n}=staff" for n in range(10, 31))}, "GROUP_RULES", "at most 20"),
    ({**ENTRA, "MR_INSTALL_SSO": None}, "ENTRA_TENANT_ID", "needs MR_INSTALL_SSO"),
    ({"MR_INSTALL_GROUPS": "both"}, "GROUPS", "needs MR_INSTALL_SSO"),
])
def test_an_answer_that_is_missing_or_wrong_stops_before_anything_is_written(_untouched, answers, name, said):
    _refused(_untouched, answers, name, said)


@pytest.mark.parametrize("number,name,said", [
    ("90002", "ENTRA_TENANT_ID", "no organization with this tenant ID"), ("700016", "ENTRA_CLIENT_ID", "no app with this client ID"),
    ("7000215", "ENTRA_CLIENT_SECRET", "the secret is wrong"), ("7000222", "ENTRA_CLIENT_SECRET", "has expired"),
])
def test_what_microsoft_refuses_stops_before_anything_is_written(_untouched, number, name, said):
    _untouched.load()
    _untouched.state["microsoft"] = [number]
    _untouched.save()
    result = _refused(_untouched, ENTRA, name, said)
    assert f"AADSTS{number}" in result.stderr


def _refused(host, answers, name, said):
    host.write_answers(**answers)
    result = host.run()
    assert result.returncode == 2, result.stdout + result.stderr
    assert f"MR_INSTALL_{name}" in result.stderr and said in result.stderr
    assert SECRET not in result.stdout + result.stderr
    assert not any((host.repo / name).exists() for name in (".env", ".env.tmp", ".install-state", "nginx/ssl"))
    assert not any(c.startswith(("build", "up", "run")) for c in host.compose_calls())
    return result


@pytest.mark.parametrize("microsoft,said", [("silent", "cannot reach login.microsoftonline.com"),
                                            ("50034", "https://login.microsoftonline.com/error?code=50034")])
def test_without_a_clear_answer_the_values_are_kept(host, microsoft, said):
    host.state["microsoft"] = [microsoft]
    host.save()
    host.write_answers(**ENTRA)
    assert said in host.install().stdout
    assert host.env_values()["AZURE_AD_CLIENT_ID"] == CLIENT


def test_an_unknown_name_in_the_answers_file_is_named(host):
    host.write_answers(MR_INSTALL_ENTRA_SECRET="x", MR_INSTALL_ADOPT="no")
    result = host.install()
    assert "MR_INSTALL_ENTRA_SECRET in" in result.stdout and "not a name this installer knows" in result.stdout
    assert result.stdout.count("not a name this installer knows") == 1


# --- the check of the sign-in page ------------------------------------------------------------

@pytest.mark.parametrize("answers,provider,address", [
    (ENTRA, "Microsoft Entra", f"https://{HOST}/login/azure/authorized"),
    (GOOGLE, "Google Workspace", f"https://{HOST}/login/google/authorized")])
@pytest.mark.parametrize("known", [True, False, None])
def test_the_provider_is_asked_whether_it_knows_the_address(host, answers, provider, address, known):
    host.state["knows_address"] = {answers["MR_INSTALL_SSO"]: known}
    host.save()
    host.write_answers(**answers)
    result = host.install()   # an unknown address is a warning
    assert (f"ok  {provider} knows the address {address}" in result.stdout) == (known is True)
    assert (f"!!  {provider} does not know this address yet. Add it there, exactly: {address}" in result.stdout) == (known is False)
    again = f"Make sure that this address is registered at {provider}, exactly:\n     {address}"
    assert (again in result.stdout) == (known is not True)


def test_a_sign_in_page_that_leads_nowhere_is_a_failed_check(host):
    host.state["sign_in_broken"] = ["oidc"]
    host.save()
    host.write_answers(**OIDC)
    result = host.run()
    assert result.returncode == 5
    assert f"XX  https://{HOST}/login/oidc does not lead to OpenID Connect: SSO provider discovery failed" in result.stdout


# --- what stands at the end of an install ----------------------------------------------------------

def test_the_end_names_only_what_is_open(host):
    host.write_answers(**SAML, MR_INSTALL_ADMIN_PASSWORD="correct horse battery")
    end = host.install().stdout.split("is running at")[1]
    assert "Sign-in:        SAML 2.0; \"admin\" under \"Sign in with a local account\"" in end
    assert re.search(r"Certificate:    self-signed, for testing only; valid until \d+ [A-Z][a-z]+ 20\d\d\n", end)
    steps = re.findall(r"^  (\d)  (.*)", end, re.M)
    assert [n for n, _ in steps] == [str(n + 1) for n in range(len(steps))]
    assert [text.split(":")[0] for _, text in steps] == [
        "Your identity provider can now read https", "Try the sign-in, in a private window", "To be administrator yourself",
        "Add your first model server", "Before others sign in, read the user agreement and set the time zone",
        "Before real use, get a certificate, start ./install.sh again and choose 3", "Back up the databases regularly"]


# --- --sso on a running install ----------------------------------------------------------------------

RESTART = ["run --rm --no-deps -T app python -m backend.app.bootstrap check", "up -d --no-deps app", "restart nginx"]


def test_a_new_client_secret_needs_two_answers(running):
    result = _sso(running, "--json", MR_INSTALL_SSO="entra", MR_INSTALL_ENTRA_CLIENT_SECRET="a~new.one")
    assert result.returncode == 0, result.stdout + result.stderr
    env = running.env_values()
    assert env["AZURE_AD_CLIENT_SECRET"] == "a~new.one" and env["AZURE_AD_TENANT_ID"] == TENANT
    assert _changes(running) == RESTART  # the databases keep running
    summary = json.loads(result.stdout)
    assert summary["mode"] == "sso" and summary["sso"] == ["entra"] and summary["groups"] == "mindrouter"
    assert running.state_values()["LAST_RUN"] == "sso" and "a~new.one" not in _traces(running, result)
    saved = next((running.repo / ".install-backups").glob("*-sso"))
    assert sorted(p.name for p in saved.iterdir()) == ["env", "pid"]  # the certificate is not touched


@pytest.mark.parametrize("answers", [ENTRA, {**ENTRA, "MR_INSTALL_GROUPS": "mindrouter"}])
def test_the_same_values_again_change_nothing(running, answers):
    before = (running.repo / ".env").read_bytes(), (running.repo / ".install-state").read_bytes()
    result = _sso(running, "--json", **answers)
    assert result.returncode == 0 and "Nothing was changed." in result.stderr
    assert json.loads(result.stdout)["mode"] == "sso"
    assert _changes(running) == []
    assert before == ((running.repo / ".env").read_bytes(), (running.repo / ".install-state").read_bytes())


def test_none_does_not_switch_sign_in_off(running):
    result = _sso(running, MR_INSTALL_SSO="none")
    assert result.returncode == 0 and "This does not switch sign-in off: docs/sso-configuration.md" in result.stdout
    assert _changes(running) == [] and running.env_values()["AZURE_AD_CLIENT_ID"] == CLIENT


def test_an_address_of_another_host_is_corrected_for_entra(running):
    shell(running, 'env_set "$ENV_FILE" AZURE_AD_REDIRECT_URI https://mindrouter.example.edu/login/azure/authorized')
    result = _sso(running, MR_INSTALL_SSO="entra")
    assert result.returncode == 0
    address = f"https://{HOST}/login/azure/authorized"
    assert running.env_values()["AZURE_AD_REDIRECT_URI"] == address and address in result.stdout


def test_a_second_provider_keeps_the_first(running):
    result = _sso(running, **OIDC)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Who signs in with Microsoft Entra today cannot use OpenID Connect" in result.stdout
    status = json.loads(running.run("--status", "--json").stdout)
    assert status["sso"] == ["entra", "oidc"] and status["groups"] == "mindrouter"
    assert "Sign-in:      Microsoft Entra, OpenID Connect, and local accounts" in running.run("--status").stdout


def test_only_the_groups_can_be_set(running):
    """An unattended run does what it is told, also when people sign in already."""
    running.state["groups"] = {"people": 12}
    running.save()
    result = _sso(running, **RULES)
    assert result.returncode == 0, result.stdout + result.stderr
    assert running.state["groups"]["decided_by"] == "both" and not running.state["groups"]["trial"]
    assert [c for c in _changes(running) if "groups" not in c] == []  # no restart for this
    # The rules are there now: another choice needs no rules.
    assert _sso(running, MR_INSTALL_GROUPS="entra").returncode == 0
    assert running.state["groups"]["decided_by"] == "entra" and len(running.state["groups"]["rules"]) == 2


def test_other_rules_that_are_there_already_stay(running):
    there = {"decided_by": "both", "rules": [f"{STAFF}=nerds"]}
    running.state["groups"] = there
    running.save()
    result = _sso(running, **RULES)
    assert result.returncode == 0
    assert f"!!  there are 1 rules already, so nothing was changed. Change rules here: https://{HOST}/admin/group-rules" in result.stdout
    assert running.state["groups"]["rules"] == there["rules"]


def test_the_groups_of_this_install_count(running):
    """Not those of a fresh one."""
    running.state["groups"] = {"list": ["guests Guests", "lab-7 Lab 7"]}
    running.save()
    result = _sso(running, **RULES)
    assert result.returncode == 2 and "'faculty' is not one of these: guests lab-7" in result.stderr
    assert _sso(running, **{**RULES, "MR_INSTALL_GROUP_RULES": f"{FACULTY}=lab-7"}).returncode == 0


def test_rules_that_cannot_be_saved_leave_the_sign_in_on(running):
    running.state["fail"] = {"run --rm --no-deps -T app python -m backend.app.bootstrap groups": 1}
    running.save()
    result = _sso(running, MR_INSTALL_SSO="entra", MR_INSTALL_ENTRA_CLIENT_SECRET="a~new.one", **RULES)
    assert result.returncode == 5 and "XX  the rules were not saved" in result.stdout
    assert f"Set them here: https://{HOST}/admin/group-rules" in result.stdout
    assert running.env_values()["AZURE_AD_CLIENT_SECRET"] == "a~new.one"


@pytest.mark.parametrize("trouble", [{"fail": {"check": 1}}, {"health": {"app": ["unhealthy"]}}])
def test_a_sign_in_change_that_fails_is_put_back(running, trouble):
    before = (running.repo / ".env").read_bytes(), (running.repo / ".install-state").read_bytes()
    running.state.update(trouble)
    running.save()
    result = _sso(running, **OIDC, MR_INSTALL_GROUPS="both", MR_INSTALL_GROUP_RULES=f"{STAFF}=staff")
    assert result.returncode == 1 and "Putting the previous settings back... done" in result.stdout
    assert before == ((running.repo / ".env").read_bytes(), (running.repo / ".install-state").read_bytes())
    assert _saved_groups(running) == []


@pytest.mark.parametrize("answers,name,said", [
    ({}, "SSO", "is missing"),
    ({"MR_INSTALL_SSO": "google"}, "GOOGLE_CLIENT_ID", "is missing"),
    ({"MR_INSTALL_GROUPS": "both"}, "GROUP_RULES", "needs at least one rule"),
    ({"MR_INSTALL_SSO": "entra", "MR_INSTALL_ENTRA_CLIENT_SECRET": CLIENT}, "ENTRA_CLIENT_SECRET", "Secret ID"),
])
def test_a_missing_answer_stops_before_the_running_install_is_touched(running, answers, name, said):
    before = (running.repo / ".env").read_bytes()
    result = _sso(running, **answers)
    assert result.returncode == 2 and f"MR_INSTALL_{name}" in result.stderr and said in result.stderr
    assert (running.repo / ".env").read_bytes() == before and _changes(running) == []


@pytest.mark.parametrize("state,said", [
    ({"app_version": "2.9.1"}, f"MindRouter runs 2.9.1, but this checkout is {VERSION}. Finish the update first"),
    ({"containers": {}}, "MindRouter does not run (app: missing). Start it first"),
])
def test_sign_in_waits_for_an_install_that_works(running, state, said):
    running.state.update(state)
    running.save()
    result = _sso(running, **ENTRA)
    assert result.returncode == 4 and said in result.stderr and _changes(running) == []


def test_sso_waits_for_an_unfinished_upgrade(running):
    shell(running, "state_set RESUME upgrade")
    result = _sso(running, **ENTRA)
    assert result.returncode == 4 and "run ./install.sh to carry on with it first" in result.stderr


def test_sso_does_not_take_over_an_install_made_by_hand(host):
    (host.repo / ".env").write_text("REDIS_PASSWORD=redis-secret-1\n")
    result = _sso(host, **ENTRA)
    assert result.returncode == 4 and "run ./install.sh first, which takes it over" in result.stderr


def test_sso_on_an_empty_host_needs_the_provider(host):
    result = host.run("--sso")
    assert result.returncode == 2 and "MR_INSTALL_SSO is missing" in result.stderr
    host.write_answers(MR_INSTALL_SSO="none")
    summary = json.loads(host.install("--sso", "--json").stdout)
    assert summary["mode"] == "install" and "sso" not in summary and "groups" not in summary


def test_an_upgrade_leaves_sign_in_alone_and_says_so(running):
    running.release(next_version(VERSION))
    running.write_answers(**OIDC)
    result = running.install()
    assert "The answers for sign-in and groups are for a first install and for --sso." in result.stdout
    assert running.env_values()["OIDC_SSO_ISSUER"] == ""
    assert running.state_values()["INSTALLED_VERSION"] == next_version(VERSION)


# --- the texts agree with the code ------------------------------------------------------------------

def _names_in_the_code():
    """What ask, need and the like read: MR_INSTALL_<name>."""
    code = re.sub(r"(?s)usage\(\) \{.*?\nEOF\n\}", "", INSTALLER)
    names = set(re.findall(r"(?:^|[\s;(!{])(?:ask|need|answer|given) ([A-Z][A-Z_]+)\b", code, re.M))
    return {"MR_INSTALL_" + name for name in names} | set(re.findall(r"\bMR_INSTALL_[A-Z_]*[A-Z]\b", code))


# For tests and for people who build: they do not answer a question.
NOT_ANSWERS = {"MR_INSTALL_SOURCED", "MR_INSTALL_WAIT_SECONDS"}


def test_help_names_every_answer():
    shown = subprocess.run(["bash", str(REPO / "install.sh"), "--help"], capture_output=True, text=True).stdout
    names = set(re.findall(r"MR_INSTALL_[A-Z_]+", shown))
    assert names == _names_in_the_code() - NOT_ANSWERS and len(names) == 21
    assert "--sso " in shown


def test_the_guide_names_every_answer():
    """Written out, so that a search finds them, and none that does not exist."""
    guide = (REPO / "docs/installer.md").read_text()
    assert set(re.findall(r"MR_INSTALL_[A-Z_]+", guide)) == _names_in_the_code() - NOT_ANSWERS


def test_the_sign_in_sample_of_the_guide_works(host):
    guide = (REPO / "docs/installer.md").read_text()
    sample = re.search(r"```bash\n(MR_INSTALL_SSO=.*?)```", guide, re.S).group(1)
    with host.answers.open("a") as answers:
        answers.write(sample)
    summary = json.loads(host.install("--json").stdout)
    assert summary["sso"] == ["entra"] and summary["groups"] == "both"
    assert [rule.split("=")[1] for rule in host.state["groups"]["rules"]] == ["faculty", "staff"]


def test_the_groups_offered_on_a_first_install_are_those_of_a_new_database(host):
    """FRESH_GROUPS is compared with the migrations in test_bootstrap_groups.py."""
    assert shell(host, "fresh_groups").stdout.splitlines() == FRESH_GROUPS
