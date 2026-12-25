import React, { useRef, useState } from 'react';
import { Sparkles, Library, Activity, Cpu, Menu, X } from 'lucide-react';
import { SystemInfo } from '../types';

interface NavbarProps {
  currentTab: string;
  onSelectTab: (tab: string, runId?: string) => void;
  hasActiveJob: boolean;
  activeRunId?: string;
  systemInfo?: SystemInfo;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentTab,
  onSelectTab,
  hasActiveJob,
  activeRunId,
  systemInfo,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const mobileMenuButtonRef = useRef<HTMLButtonElement>(null);

  const selectMobileTab = (tab: string) => {
    onSelectTab(tab);
    setMobileMenuOpen(false);
    mobileMenuButtonRef.current?.focus();
  };

  return (
    <header
      className="sticky top-0 z-40 bg-surface-50/90 backdrop-blur-md border-b border-surface-border"
      onKeyDown={(event) => {
        if (mobileMenuOpen && event.key === 'Escape') {
          setMobileMenuOpen(false);
          mobileMenuButtonRef.current?.focus();
        }
      }}
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        {/* Brand */}
        <div className="flex items-center gap-8">
          <button
            onClick={() => {
              onSelectTab('home');
              setMobileMenuOpen(false);
            }}
            className="flex items-center gap-2.5 group text-left"
          >
            <svg
              viewBox="0 0 128 128"
              fill="none"
              aria-hidden="true"
              className="w-8 h-8 flex-shrink-0 transition-transform group-hover:scale-105"
            >
              <path d="M64 62 C64 36 46 20 22 22 C22 46 38 64 64 62 Z" fill="#4A7C59" />
              <path d="M64 62 C64 32 84 14 108 16 C108 42 90 62 64 62 Z" fill="#8CC462" />
              <rect x="38" y="68" width="52" height="44" rx="14" fill="#1E4631" />
              <rect x="52" y="82" width="24" height="16" rx="5" fill="#F6F8F1" />
            </svg>
            <div>
              <span className="font-semibold text-stone-900 tracking-tight text-base group-hover:text-sage-800 transition-colors">
                PruneQuest Studio
              </span>
              <span className="text-[10px] uppercase font-bold text-sage-600 block tracking-widest -mt-0.5">
                Local Pruning
              </span>
            </div>
          </button>

          {/* Navigation Links */}
          <nav aria-label="Main navigation" className="hidden md:flex items-center gap-1">
            <button
              onClick={() => onSelectTab('home')}
              className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                currentTab === 'home'
                  ? 'bg-surface-200 text-stone-900'
                  : 'text-stone-600 hover:text-stone-900 hover:bg-surface-100'
              }`}
            >
              Overview
            </button>
            <button
              onClick={() => onSelectTab('new')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                currentTab === 'new'
                  ? 'bg-surface-200 text-stone-900'
                  : 'text-stone-600 hover:text-stone-900 hover:bg-surface-100'
              }`}
            >
              <Sparkles className="w-4 h-4 text-sage-600" />
              New Optimization
            </button>
            <button
              onClick={() => onSelectTab('library')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                currentTab === 'library'
                  ? 'bg-surface-200 text-stone-900'
                  : 'text-stone-600 hover:text-stone-900 hover:bg-surface-100'
              }`}
            >
              <Library className="w-4 h-4 text-stone-500" />
              Library
            </button>
          </nav>
        </div>

        {/* Right Status Section */}
        <div className="flex items-center gap-3">
          {/* Active Job Alert */}
          {hasActiveJob && (
            <button
              onClick={() => onSelectTab('running', activeRunId)}
              className="flex items-center gap-2 bg-sage-50 border border-sage-200 px-3 py-1 rounded-full text-xs font-semibold text-sage-900 hover:bg-sage-100 transition-colors"
            >
              <span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping" />
              <Activity className="w-3.5 h-3.5 text-sage-700" />
              <span>Optimizing {activeRunId ? `(${activeRunId.slice(0, 16)}...)` : ''}</span>
            </button>
          )}

          {/* Hardware Indicator */}
          {systemInfo && (
            <div className="hidden lg:flex items-center gap-1.5 px-2.5 py-1 bg-surface-100 border border-surface-border rounded-lg text-xs text-stone-600">
              <Cpu className="w-3.5 h-3.5 text-sage-700" />
              <span className="font-medium text-stone-800">
                {systemInfo.cuda_available ? systemInfo.device_name : 'CPU Only'}
              </span>
              {systemInfo.cuda_available && (
                <span className="text-stone-400">
                  ({systemInfo.vram_free_gb.toFixed(1)} / {systemInfo.vram_total_gb.toFixed(1)} GB)
                </span>
              )}
            </div>
          )}

          <button
            ref={mobileMenuButtonRef}
            type="button"
            aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-navigation"
            onClick={() => setMobileMenuOpen((open) => !open)}
            className="md:hidden inline-flex h-10 w-10 items-center justify-center rounded-lg text-stone-700 hover:bg-surface-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sage-700"
          >
            {mobileMenuOpen ? (
              <X className="h-5 w-5" aria-hidden="true" />
            ) : (
              <Menu className="h-5 w-5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      <nav
        id="mobile-navigation"
        aria-label="Mobile navigation"
        hidden={!mobileMenuOpen}
        className="md:hidden border-t border-surface-border px-4 py-2"
      >
        {mobileMenuOpen && (
          <div className="mx-auto flex max-w-7xl flex-col gap-1">
            <button
              type="button"
              aria-current={currentTab === 'home' ? 'page' : undefined}
              onClick={() => selectMobileTab('home')}
              className={`w-full rounded-lg px-3 py-2 text-left text-sm font-medium transition-colors ${
                currentTab === 'home'
                  ? 'bg-surface-200 text-stone-900'
                  : 'text-stone-600 hover:bg-surface-100 hover:text-stone-900'
              }`}
            >
              Overview
            </button>
            <button
              type="button"
              aria-current={currentTab === 'new' ? 'page' : undefined}
              onClick={() => selectMobileTab('new')}
              className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm font-medium transition-colors ${
                currentTab === 'new'
                  ? 'bg-surface-200 text-stone-900'
                  : 'text-stone-600 hover:bg-surface-100 hover:text-stone-900'
              }`}
            >
              <Sparkles className="h-4 w-4 text-sage-600" aria-hidden="true" />
              New Optimization
            </button>
            <button
              type="button"
              aria-current={currentTab === 'library' ? 'page' : undefined}
              onClick={() => selectMobileTab('library')}
              className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm font-medium transition-colors ${
                currentTab === 'library'
                  ? 'bg-surface-200 text-stone-900'
                  : 'text-stone-600 hover:bg-surface-100 hover:text-stone-900'
              }`}
            >
              <Library className="h-4 w-4 text-stone-500" aria-hidden="true" />
              Library
            </button>
          </div>
        )}
      </nav>
    </header>
  );
};
