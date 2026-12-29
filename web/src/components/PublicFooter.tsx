import React from "react";
import { Link } from "react-router-dom";
import { ArrowUpRight, CheckCircle2, Lock, Scale, Server } from "lucide-react";

export default function PublicFooter() {
  return (
    <footer className="border-t border-slate-800/80 bg-slate-950 text-slate-400">
      <div className="mx-auto max-w-7xl px-4 py-14 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12">
          {/* Editorial Colophon */}
          <div className="lg:col-span-5">
            <div className="flex items-baseline gap-1.5">
              <span className="font-mono text-sm font-medium tracking-tight text-slate-100">
                SYNQRA
              </span>
              <span className="font-display text-2xl italic text-emerald-300">Scholar</span>
            </div>
            <p className="mt-3 max-w-md text-sm leading-relaxed text-slate-400">
              Evidence-first agentic literature review and scholarly verification studio. Every
              synthesized claim resolves deterministically to an indexed source UUID, page number,
              and character offset before export.
            </p>
            <div className="mt-5 flex flex-wrap gap-2">
              <span className="inline-flex items-center gap-1.5 rounded border border-slate-800 bg-slate-900/70 px-2.5 py-1 font-mono text-[11px] text-slate-300">
                <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                pgvector HNSW + tsvector RRF
              </span>
              <span className="inline-flex items-center gap-1.5 rounded border border-slate-800 bg-slate-900/70 px-2.5 py-1 font-mono text-[11px] text-slate-300">
                <Lock className="h-3 w-3 text-sky-400" />
                AES-256-GCM + Ephemeral BYOK
              </span>
              <span className="inline-flex items-center gap-1.5 rounded border border-slate-800 bg-slate-900/70 px-2.5 py-1 font-mono text-[11px] text-slate-300">
                <Scale className="h-3 w-3 text-amber-400" />
                100% Permissive PDF Stack
              </span>
            </div>
          </div>

          {/* Navigation Columns */}
          <div className="grid grid-cols-2 gap-8 sm:grid-cols-3 lg:col-span-7">
            <div>
              <h3 className="text-xs font-semibold text-slate-200">Platform</h3>
              <ul className="mt-3 space-y-2.5 text-sm">
                <li>
                  <Link to="/" className="hover:text-slate-100 transition-colors">
                    Overview
                  </Link>
                </li>
                <li>
                  <Link to="/demo" className="hover:text-emerald-300 transition-colors">
                    Zero-Token Paper Demo
                  </Link>
                </li>
                <li>
                  <Link to="/architecture" className="hover:text-sky-300 transition-colors">
                    Architecture & Live Telemetry
                  </Link>
                </li>
                <li>
                  <Link
                    to="/app"
                    className="inline-flex items-center gap-1 text-slate-200 hover:text-emerald-300 transition-colors"
                  >
                    <span>Research Studio</span>
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </Link>
                </li>
              </ul>
            </div>

            <div>
              <h3 className="text-xs font-semibold text-slate-200">Scholarly Corpus</h3>
              <ul className="mt-3 space-y-2 font-mono text-xs text-slate-400">
                <li>OpenAlex Works API</li>
                <li>Crossref DOI Metadata</li>
                <li>arXiv Open Preprints</li>
                <li>Semantic Scholar Graph</li>
                <li>PubMed / Europe PMC</li>
              </ul>
            </div>

            <div className="col-span-2 sm:col-span-1">
              <h3 className="text-xs font-semibold text-slate-200">Forever-$0 Guardrails</h3>
              <ul className="mt-3 space-y-2 text-xs text-slate-400">
                <li className="flex items-center gap-1.5">
                  <Server className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                  <span>Scale-to-zero ACA + Neon PG16</span>
                </li>
                <li className="font-mono text-[11px] text-slate-400">
                  Log Cap: 0.15 GB/day (&le;4.65 GB/mo)
                </li>
                <li className="font-mono text-[11px] text-slate-400">
                  PDF Engine: pypdf + pypdfium2
                </li>
                <li className="font-mono text-[11px] text-slate-400">
                  Exports: MD · DOCX · LaTeX · BibTeX
                </li>
              </ul>
            </div>
          </div>
        </div>

        <div className="mt-10 flex flex-col items-start justify-between gap-3 border-t border-slate-800/80 pt-6 text-xs text-slate-500 sm:flex-row sm:items-center">
          <p>
            SYNQRA Scholar — Built for verifiable synthesis, transparent multi-key resilience, and
            zero vendor lock-in.
          </p>
          <p className="font-mono text-[11px] text-slate-500">
            RRF(k=60) · Headroom(85%) · Deterministic UUID Gate
          </p>
        </div>
      </div>
    </footer>
  );
}
