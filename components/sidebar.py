"""Authentication, session management, theme styling, and sidebar component."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from database.connection import get_db_session
from database.repository import add_audit_log, count_users, create_user, get_user_by_username
from utils.security import sign_token, verify_password, verify_signed_token


def inject_theme_css() -> None:
    """Apply clean, minimalistic light-theme styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .ids-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .ids-metric-label {
            font-size: 0.78rem;
            color: #475569;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }
        .ids-metric-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .ids-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .ids-badge-low { background: #DCFCE7; color: #166534; }
        .ids-badge-review { background: #FEF3C7; color: #92400E; }
        .ids-badge-high { background: #FEE2E2; color: #991B1B; }
        .ids-badge-inconclusive { background: #E2E8F0; color: #334155; }
        .ids-badge-notdoc { background: #F1F5F9; color: #334155; border: 1px solid #94A3B8; }
        .ids-badge-blue { background: #DBEAFE; color: #1E40AF; }
        .ids-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.4rem 0 0.8rem 0;
        }
        .ids-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.3rem 0.65rem;
            border-radius: 8px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid #E2E8F0;
            background: #FFFFFF;
        }
        .ids-chip-ok { border-color: #BBF7D0; background: #F0FDF4; color: #166534; }
        .ids-chip-warn { border-color: #FDE68A; background: #FFFBEB; color: #92400E; }
        .ids-chip-bad { border-color: #FECACA; background: #FEF2F2; color: #991B1B; }
        .ids-chip-muted { border-color: #E2E8F0; background: #F8FAFC; color: #475569; }
        .ids-banner-neutral {
            background-color: #EFF6FF;
            border-left: 4px solid #2563EB;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            color: #1E293B;
            font-size: 0.92rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_current_user() -> dict | None:
    """Return authenticated user dict from Streamlit session state if valid."""
    user = st.session_state.get("auth_user")
    token = st.session_state.get("auth_token")
    if not user or not token:
        return None
    verified = verify_signed_token(token, get_settings().secret_key)
    if verified != user.get("id"):
        st.session_state.pop("auth_user", None)
        st.session_state.pop("auth_token", None)
        return None
    return user


def _login_user(user_obj) -> None:
    user_dict = {
        "id": str(user_obj.id),
        "username": user_obj.username,
        "email": user_obj.email,
        "full_name": user_obj.full_name,
        "role": user_obj.role,
    }
    st.session_state["auth_user"] = user_dict
    st.session_state["auth_token"] = sign_token(user_dict["id"], get_settings().secret_key)


def logout_current_user() -> None:
    user = st.session_state.get("auth_user")
    if user:
        try:
            with get_db_session() as session:
                add_audit_log(session, action="USER_LOGOUT", actor_user_id=user["id"])
        except Exception:
            pass
    for key in ("auth_user", "auth_token", "active_case_id", "unmask_case_ids"):
        st.session_state.pop(key, None)


def render_auth_gate() -> bool:
    """Render login or first-time admin setup when unauthenticated. Returns True if signed in."""
    if get_current_user() is not None:
        return True

    with get_db_session() as session:
        existing_users = count_users(session)

    col_l, col_mid, col_r = st.columns([1, 1.4, 1])
    with col_mid:
        st.markdown("## IdentityShield")
        st.caption("Preliminary Identity Document Analysis & Risk Assessment Platform")

        if existing_users == 0:
            st.info(
                "No user accounts exist yet. Create the initial Administrator account to initialize access control."
            )
            with st.form("bootstrap_admin_form"):
                full_name = st.text_input("Full Name", value="System Administrator")
                username = st.text_input("Admin Username", value="admin")
                email = st.text_input("Admin Email", value="admin@identityshield.local")
                password = st.text_input("Password (minimum 8 characters)", type="password")
                confirm = st.text_input("Confirm Password", type="password")
                submitted = st.form_submit_button("Create Administrator Account", type="primary", use_container_width=True)

            if submitted:
                if not username.strip() or not email.strip() or not full_name.strip():
                    st.error("All fields are required.")
                elif password != confirm:
                    st.error("Passwords do not match.")
                elif len(password) < 8:
                    st.error("Password must be at least 8 characters long.")
                else:
                    try:
                        with get_db_session() as session:
                            admin = create_user(
                                session,
                                username=username,
                                email=email,
                                full_name=full_name,
                                plain_password=password,
                                role="admin",
                            )
                            add_audit_log(session, action="INITIAL_ADMIN_CREATED", actor_user_id=admin.id)
                            _login_user(admin)
                        st.success("Administrator account created.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not create administrator account: {exc}")
            return False

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

        if submitted:
            with get_db_session() as session:
                user = get_user_by_username(session, username)
                if user and user.is_active and verify_password(password, user.password_hash):
                    add_audit_log(session, action="USER_LOGIN", actor_user_id=user.id)
                    _login_user(user)
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        st.caption(
            "Authorized personnel only. Contact your administrator if you need an account or role update."
        )
    return False


def render_sidebar_footer(user: dict) -> None:
    """Render user profile card, live review count, and logout control in the sidebar."""
    from database.repository import get_dashboard_metrics

    pending_review = 0
    try:
        with get_db_session() as session:
            m = get_dashboard_metrics(
                session,
                requesting_user_id=user["id"],
                requesting_user_role=user["role"],
            )
            pending_review = int(m.get("cases_requiring_review", 0))
    except Exception:
        pass

    with st.sidebar:
        st.divider()
        st.markdown(f"**{user['full_name']}**")
        st.caption(f"@{user['username']} · Role: `{user['role'].upper()}`")
        if pending_review > 0:
            st.markdown(
                f'<span class="ids-badge ids-badge-review">{pending_review} Case(s) Pending Review</span>',
                unsafe_allow_html=True,
            )
            st.write("")
        if st.button("Sign Out", use_container_width=True):
            logout_current_user()
            st.rerun()
