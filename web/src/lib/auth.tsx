import React, { createContext, useContext, useEffect, useMemo, useState } from "react";
import { PublicClientApplication, type AccountInfo } from "@azure/msal-browser";
import { api, hasAnyBrowserBYOK, registerAccessTokenGetter } from "./api";
import type { PublicAppConfig } from "../types";

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  mode: "entra_id" | "local_dev" | "visitor_byok";
}

interface AuthContextValue {
  config: PublicAppConfig | null;
  loading: boolean;
  user: AuthUser | null;
  signIn: () => Promise<void>;
  signInAsVisitorBYOK: () => void;
  signOut: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);
const DEV_SESSION_KEY = "synqra.dev.session.v1";

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [config, setConfig] = useState<PublicAppConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [msalInstance, setMsalInstance] = useState<PublicClientApplication | null>(null);
  const [account, setAccount] = useState<AccountInfo | null>(null);
  const [devProfile, setDevProfile] = useState<{ id: string; name: string } | null>(() => {
    try {
      const raw = window.localStorage.getItem(DEV_SESSION_KEY);
      return raw ? JSON.parse(raw) : { id: "local-researcher", name: "Local Researcher" };
    } catch {
      return { id: "local-researcher", name: "Local Researcher" };
    }
  });
  const [visitorByokActive, setVisitorByokActive] = useState<boolean>(() => hasAnyBrowserBYOK());

  useEffect(() => {
    const syncByok = () => setVisitorByokActive(hasAnyBrowserBYOK());
    window.addEventListener("synqra-byok-updated", syncByok);
    return () => window.removeEventListener("synqra-byok-updated", syncByok);
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const cfg = await api.getPublicConfig();
        if (!active) return;
        setConfig(cfg);

        if (
          cfg.identity_provider === "entra_id" &&
          cfg.entra_tenant_id &&
          cfg.entra_spa_client_id
        ) {
          const pca = new PublicClientApplication({
            auth: {
              clientId: cfg.entra_spa_client_id,
              authority: `https://login.microsoftonline.com/${cfg.entra_tenant_id}`,
              redirectUri: window.location.origin,
            },
            cache: {
              cacheLocation: "sessionStorage",
              storeAuthStateInCookie: false,
            },
          });
          await pca.initialize();
          const redirectResult = await pca.handleRedirectPromise();
          const accounts = pca.getAllAccounts();
          const chosen = redirectResult?.account || accounts[0] || null;
          if (chosen) {
            pca.setActiveAccount(chosen);
            setAccount(chosen);
          }
          setMsalInstance(pca);

          registerAccessTokenGetter(async () => {
            const acc = pca.getActiveAccount() || pca.getAllAccounts()[0];
            if (!acc) return null;
            const scope = cfg.entra_api_audience
              ? `${cfg.entra_api_audience.replace(/\/$/, "")}/access_as_user`
              : "User.Read";
            try {
              const res = await pca.acquireTokenSilent({ scopes: [scope], account: acc });
              return res.accessToken;
            } catch {
              return null;
            }
          });
        } else {
          // Local development mode: attach deterministic dev-user bearer token
          registerAccessTokenGetter(async () => {
            try {
              const saved = window.localStorage.getItem(DEV_SESSION_KEY);
              const parsed = saved ? JSON.parse(saved) : { id: "local-researcher" };
              return parsed?.id ? `dev-user:${parsed.id}` : null;
            } catch {
              return "dev-user:local-researcher";
            }
          });
        }
      } catch {
        // Fallback offline/dev config if backend isn't booted yet
        setConfig({
          app_env: "development",
          identity_provider: "local_dev",
          entra_tenant_id: "",
          entra_spa_client_id: "",
          entra_api_audience: "",
          allow_visitor_byok: true,
          supported_discovery_providers: [
            "openalex",
            "crossref",
            "arxiv",
            "semantic_scholar",
            "pubmed",
          ],
          supported_export_formats: ["markdown", "docx", "latex", "bibtex"],
        });
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const user = useMemo<AuthUser | null>(() => {
    if (!config) return null;
    if (config.identity_provider === "entra_id") {
      if (account) {
        return {
          id: account.localAccountId || account.homeAccountId,
          name: account.name || account.username || "Researcher",
          email: account.username || "",
          mode: "entra_id",
        };
      }
      if (config.allow_visitor_byok && visitorByokActive) {
        return {
          id: "visitor-byok",
          name: "BYOK Guest Researcher",
          email: "Browser-Only Session Key",
          mode: "visitor_byok",
        };
      }
      return null;
    }
    if (devProfile) {
      return {
        id: devProfile.id,
        name: devProfile.name,
        email: "local-development@synqra.local",
        mode: "local_dev",
      };
    }
    return null;
  }, [config, account, devProfile, visitorByokActive]);

  const signIn = async () => {
    if (config?.identity_provider === "entra_id" && msalInstance) {
      const scope = config.entra_api_audience
        ? `${config.entra_api_audience.replace(/\/$/, "")}/access_as_user`
        : "User.Read";
      const res = await msalInstance.loginPopup({ scopes: [scope] });
      if (res.account) {
        msalInstance.setActiveAccount(res.account);
        setAccount(res.account);
      }
      return;
    }
    const next = { id: "local-researcher", name: "Local Researcher" };
    window.localStorage.setItem(DEV_SESSION_KEY, JSON.stringify(next));
    setDevProfile(next);
  };

  const signInAsVisitorBYOK = () => {
    setVisitorByokActive(hasAnyBrowserBYOK());
  };

  const signOut = async () => {
    if (config?.identity_provider === "entra_id" && msalInstance && account) {
      await msalInstance.logoutPopup({ account });
      setAccount(null);
      return;
    }
    window.localStorage.removeItem(DEV_SESSION_KEY);
    setDevProfile(null);
  };

  return (
    <AuthContext.Provider
      value={{ config, loading, user, signIn, signInAsVisitorBYOK, signOut }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
