import { Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";

const LandingPage = lazy(() => import("./pages/LandingPage"));
const ShowcaseDemoPage = lazy(() => import("./pages/ShowcaseDemoPage"));
const ArchitectureDocsPage = lazy(() => import("./pages/ArchitectureDocsPage"));
const StudioShell = lazy(() => import("./pages/StudioShell"));

function RouteLoader() {
  return (
    <div className="min-h-screen bg-slate-950 flex items-center justify-center text-slate-400 font-mono text-sm">
      <div className="flex items-center gap-3">
        <span className="h-2.5 w-2.5 rounded-full bg-emerald-400 animate-pulse" />
        <span>Loading SYNQRA Scholar…</span>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <Suspense fallback={<RouteLoader />}>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/demo" element={<ShowcaseDemoPage />} />
        <Route path="/architecture" element={<ArchitectureDocsPage />} />
        <Route path="/app/*" element={<StudioShell />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  );
}
