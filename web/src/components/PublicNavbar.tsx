import React, { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  ArrowUpRight,
  Cpu,
  FlaskConical,
  KeyRound,
  Menu,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import { useAuth } from "../lib/auth";
import { api, loadBrowserBYOK } from "../lib/api";

interface PublicNavbarProps {
  onOpenByokModal?: () => void;
}

export default function PublicNavbar({ onOpenByokModal }: PublicNavbarProps) {
  const location = useLocation();
  const { user } = useAuth();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [byokCount, setByokCount] = useState<number>(() => countBrowserKeys());
  const [slotTelemetry, setSlotTelemetry] = useState<{
    healthy: number;
    total: number;
    429: number;
  } | null>(null);

  useEffect(() => {
    let active = true;
    api
      .getOrchestratorHealth()
      .then((snap) => {
        if (!active) return;
        const total = snap.total_slots ?? snap.slots?.length ?? 3;
        const healthy = snap.total_healthy_slots ?? snap.healthy_slots ?? total;
        const rate429 = snap.summary?.total_429s ?? 0;
        setSlotTelemetry({ healthy, total, 429: rate429 });
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    const syncKeys = () => setByokCount(countBrowserKeys());
    window.addEventListener("synqra-byok-updated", syncKeys);
    return () => window.removeEventListener("synqra-byok-updated", syncKeys);
  }, []);

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen]);

  const navItems = [
    { label: "Overview", to: "/", exact: true },
    { label: "Interactive Demo", to: "/demo", exact: false, icon: FlaskConical },
    { label: "Orchestrator", to: "/architecture", exact: false, icon: Cpu },
    { label: "Studio", to: "/app", exact: false },
  ];

  const isActive = (to: string, exact: boolean) =>
    exact ? location.pathname === to : location.pathname.startsWith(to);

  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        {/* Brand Mark */}
        <div className="flex items-center gap-5">
          <Link
            to="/"
            className="group flex items-center gap-2.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/70 rounded-md"
          >
            <div className="relative flex h-8 w-8 items-center justify-center rounded-md border border-emerald-500/30 bg-slate-900 text-emerald-400 transition-colors group-hover:border-emerald-400/60 group-hover:bg-slate-900/90">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                className="h-4 w-4"
                stroke="currentColor"
                strokeWidth="1.75"
                aria-hidden="true"
              >
                <path d="M4 6.5h10M4 12h16M4 17.5h12" strokeLinecap="round" />
                <circle cx="18" cy="6.5" r="2" className="fill-emerald-400/20 stroke-emerald-400" />
                <circle cx="19" cy="17.5" r="1.75" className="fill-sky-400/20 stroke-sky-400" />
              </svg>
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="font-mono text-sm font-medium tracking-tight text-slate-100">
                SYNQRA
              </span>
              <span className="font-display text-xl italic tracking-normal text-emerald-300">
                Scholar
              </span>
            </div>
          </Link>

          {/* Live Status Pill — Compact & Zero-Overflow at 1280px/1440p Demo Resolutions */}
          <Link
            to="/architecture"
            className="hidden xl:flex shrink-0 whitespace-nowrap items-center gap-1.5 rounded-full border border-emerald-500/25 bg-slate-900/90 px-2.5 py-1 text-xs text-slate-200 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)] transition hover:border-emerald-400/50"
          >
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
            </span>
            <span className="font-mono text-[10.5px] tracking-tight text-slate-200">
              {slotTelemetry
                ? `${slotTelemetry.healthy}/${slotTelemetry.total} ARMED · ${slotTelemetry[429]}×429 · $0/MO`
                : "3/3 ARMED · 0×429 · $0/MO"}
            </span>
            {byokCount > 0 && (
              <span className="ml-0.5 rounded-full bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300 border border-emerald-500/30">
                +{byokCount} BYOK
              </span>
            )}
          </Link>
        </div>

        {/* Desktop Nav */}
        <nav aria-label="Primary" className="hidden md:flex shrink-0 items-center gap-1">
          {navItems.map((item) => {
            const active = isActive(item.to, item.exact);
            return (
              <Link
                key={item.to}
                to={item.to}
                className={`relative whitespace-nowrap rounded-md px-2.5 lg:px-3 py-1.5 text-xs lg:text-sm transition-colors ${
                  active
                    ? "bg-slate-900 text-slate-50 font-medium"
                    : "text-slate-400 hover:text-slate-100 hover:bg-slate-900/50"
                }`}
              >
                {item.label}
                {active && (
                  <span className="absolute inset-x-3 -bottom-[13px] h-[2px] bg-emerald-400 rounded-full" />
                )}
              </Link>
            );
          })}
        </nav>

        {/* Right Actions */}
        <div className="hidden md:flex shrink-0 items-center gap-2">
          {onOpenByokModal && (
            <button
              type="button"
              onClick={onOpenByokModal}
              className="inline-flex shrink-0 whitespace-nowrap items-center gap-1.5 rounded-md border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:border-slate-700 hover:bg-slate-800/80 hover:text-slate-100 cursor-pointer"
            >
              <KeyRound className="h-3.5 w-3.5 text-sky-400" />
              <span>{byokCount > 0 ? `BYOK (${byokCount})` : "Quick BYOK"}</span>
            </button>
          )}

          <Link
            to="/app"
            className="inline-flex shrink-0 whitespace-nowrap items-center gap-1.5 rounded-md bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 shadow-sm transition-colors hover:bg-emerald-400 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400"
          >
            {user ? (
              <>
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>Open Research Studio</span>
              </>
            ) : (
              <>
                <Sparkles className="h-3.5 w-3.5" />
                <span>Launch Studio / Sign In</span>
              </>
            )}
            <ArrowUpRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        {/* Mobile Menu Button */}
        <div className="flex items-center gap-2 md:hidden">
          <Link
            to="/demo"
            className="rounded-md border border-slate-800 bg-slate-900/80 px-2.5 py-1 text-xs font-medium text-emerald-300"
          >
            0-Token Demo
          </Link>
          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-expanded={mobileOpen}
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
            className="inline-flex h-9 w-9 items-center justify-center rounded-md border border-slate-800 bg-slate-900/70 text-slate-200 hover:bg-slate-800"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="border-t border-slate-800/80 bg-slate-950/98 px-4 pt-3 pb-5 md:hidden">
          <div className="mb-3 flex items-center justify-between rounded-md border border-slate-800/80 bg-slate-900/60 px-3 py-2">
            <div className="flex items-center gap-2 text-xs text-slate-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              <span className="font-mono text-[11px]">$0 Forever · BYOK Ready</span>
            </div>
            {byokCount > 0 && (
              <span className="font-mono text-[11px] text-emerald-400">
                {byokCount} browser {byokCount === 1 ? "key" : "keys"}
              </span>
            )}
          </div>

          <nav className="flex flex-col space-y-1">
            {navItems.map((item) => {
              const active = isActive(item.to, item.exact);
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  className={`flex items-center justify-between rounded-md px-3 py-2.5 text-sm ${
                    active
                      ? "bg-slate-900 text-emerald-300 font-medium border border-slate-800"
                      : "text-slate-300 hover:bg-slate-900/60 hover:text-slate-100"
                  }`}
                >
                  <span>{item.label}</span>
                  <ArrowUpRight className="h-4 w-4 text-slate-500" />
                </Link>
              );
            })}
          </nav>

          <div className="mt-4 flex flex-col gap-2 border-t border-slate-800/80 pt-4">
            {onOpenByokModal && (
              <button
                type="button"
                onClick={() => {
                  setMobileOpen(false);
                  onOpenByokModal();
                }}
                className="flex w-full items-center justify-center gap-2 rounded-md border border-slate-800 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-slate-700"
              >
                <KeyRound className="h-3.5 w-3.5 text-sky-400" />
                <span>Configure Browser-Only BYOK</span>
              </button>
            )}
            <Link
              to="/app"
              className="flex w-full items-center justify-center gap-2 rounded-md bg-emerald-500 px-3.5 py-2.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
            >
              <span>{user ? "Open Research Studio" : "Launch Studio / Sign In"}</span>
              <ArrowUpRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      )}
    </header>
  );
}

function countBrowserKeys(): number {
  const store = loadBrowserBYOK();
  return Object.values(store.keys).reduce(
    (sum, list) => sum + (Array.isArray(list) ? list.filter((k) => k.trim().length > 0).length : 0),
    0,
  );
}
