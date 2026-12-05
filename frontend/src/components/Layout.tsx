import React, { useState, useEffect } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  Eye,
  LayoutDashboard,
  ImagePlus,
  Database,
  BrainCircuit,
  LineChart,
  Search,
  History,
  FileText,
  BookOpen,
  Menu,
  X,
  Github,
  UserCheck,
  Mail,
  LogOut,
  ShieldCheck,
  Server,
} from 'lucide-react';
import { DisclaimerBanner } from './DisclaimerBanner';
import {
  getResearcherProfile,
  saveResearcherProfile,
  signOutResearcher,
  ResearcherProfile,
} from '../services/researcherAuth';
import { getActiveApiBaseUrl } from '../services/api';

export const Layout: React.FC = () => {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [profileModalOpen, setProfileModalOpen] = useState(false);
  const [contactModalOpen, setContactModalOpen] = useState(false);
  const [profile, setProfile] = useState<ResearcherProfile>(() => getResearcherProfile());
  const [formState, setFormState] = useState<ResearcherProfile>(() => getResearcherProfile());

  const location = useLocation();

  useEffect(() => {
    const sync = () => {
      const next = getResearcherProfile();
      setProfile(next);
      setFormState(next);
    };
    window.addEventListener('bloodeye-profile-updated', sync);
    return () => window.removeEventListener('bloodeye-profile-updated', sync);
  }, []);

  const navItems = [
    { path: '/', label: 'Unified Lab & Platform', icon: ImagePlus },
    { path: '/dashboard', label: 'Research Dashboard', icon: LayoutDashboard },
    { path: '/analysis', label: 'AI Analysis Lab', icon: Eye },
    { path: '/evaluation', label: 'Model Evaluation', icon: LineChart },
    { path: '/research', label: 'Research & Docs', icon: BookOpen },
    { path: '/xai', label: 'Explainable AI', icon: Search },
    { path: '/datasets', label: 'Dataset Management', icon: Database },
    { path: '/training', label: 'Model Training', icon: BrainCircuit },
    { path: '/history', label: 'Experiment History', icon: History },
    { path: '/reports', label: 'Reports & Export', icon: FileText },
  ];

  const toggleSidebar = () => setSidebarOpen((prev) => !prev);

  const currentNav = navItems.find((item) => item.path === location.pathname);
  const pageTitle = currentNav ? currentNav.label : 'BloodEye Research Platform';

  const handleSaveProfile = (e: React.FormEvent) => {
    e.preventDefault();
    const updated = saveResearcherProfile({
      ...formState,
      authenticated: true,
    });
    setProfile(updated);
    setProfileModalOpen(false);
  };

  return (
    <div className="flex h-screen bg-slate-50 overflow-hidden">
      {/* Mobile sidebar backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-navy-950/60 backdrop-blur-xs z-20 lg:hidden"
          onClick={toggleSidebar}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar Navigation */}
      <aside
        aria-label="Primary Sidebar Navigation"
        className={`fixed lg:static inset-y-0 left-0 z-30 w-64 bg-navy-950 text-white flex flex-col justify-between transform transition-transform duration-300 ease-in-out lg:transform-none border-r border-slate-800/80 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex flex-col flex-1 min-h-0">
          <div className="flex items-center justify-between h-16 px-5 bg-navy-950 border-b border-slate-800 shrink-0">
            <div className="flex items-center space-x-2.5">
              <div className="p-1.5 rounded-lg bg-cyan-500/15 border border-cyan-500/30">
                <Eye className="w-6 h-6 text-cyan-400" />
              </div>
              <div>
                <span className="text-lg font-extrabold tracking-tight block leading-none">BloodEye</span>
                <span className="text-[10px] font-mono text-cyan-400/90">BIOMEDICAL AI LAB</span>
              </div>
            </div>
            <button
              onClick={toggleSidebar}
              className="lg:hidden p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
              aria-label="Close navigation menu"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          <div className="py-4 flex-1 overflow-y-auto">
            <p className="px-5 text-[10px] font-mono font-bold text-slate-500 uppercase tracking-widest mb-2">
              Research Workspace
            </p>
            <nav className="space-y-0.5 px-2.5">
              {navItems.map((item) => {
                const Icon = item.icon;
                const active = location.pathname === item.path;
                return (
                  <NavLink
                    key={item.path}
                    to={item.path}
                    className={`flex items-center px-3.5 py-2.5 rounded-xl text-xs font-semibold transition-all ${
                      active
                        ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm'
                        : 'text-slate-300 hover:bg-slate-900 hover:text-white border border-transparent'
                    }`}
                    onClick={() => setSidebarOpen(false)}
                  >
                    <Icon className={`w-4 h-4 mr-3 shrink-0 ${active ? 'text-cyan-400' : 'text-slate-400'}`} />
                    <span className="truncate">{item.label}</span>
                  </NavLink>
                );
              })}
            </nav>
          </div>
        </div>

        {/* Researcher Session & Profile Card */}
        <div className="p-4 border-t border-slate-800 bg-navy-900/70 shrink-0 space-y-2.5">
          <button
            onClick={() => setProfileModalOpen(true)}
            className="w-full flex items-center space-x-3 p-2 rounded-xl hover:bg-slate-800/80 transition text-left"
            aria-label="Manage researcher profile and backend endpoint"
          >
            <div className="w-9 h-9 rounded-full bg-cyan-500/20 border border-cyan-500/40 flex items-center justify-center text-cyan-300 font-bold text-sm shrink-0">
              {profile.name.charAt(0).toUpperCase()}
            </div>
            <div className="min-w-0 flex-1">
              <p className="text-xs font-bold text-white truncate">{profile.name}</p>
              <p className="text-[10px] font-mono text-slate-400 truncate">
                {profile.authenticated ? profile.role : 'Sign in / Settings'}
              </p>
            </div>
          </button>

          <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 px-1">
            <a
              href="https://github.com/BKiran27/BloodEye"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-cyan-400 flex items-center space-x-1 transition"
            >
              <Github className="w-3.5 h-3.5" />
              <span>GitHub</span>
            </a>
            <button onClick={() => setContactModalOpen(true)} className="hover:text-cyan-400 transition">
              Project Info
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <DisclaimerBanner />

        <header className="bg-white/95 backdrop-blur-md border-b border-slate-200 h-14 px-4 sm:px-6 lg:px-8 flex items-center justify-between z-10 shrink-0 no-print">
          <div className="flex items-center min-w-0">
            <button
              onClick={toggleSidebar}
              className="mr-3 p-1.5 rounded-lg text-slate-600 hover:bg-slate-100 lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <h1 className="text-base sm:text-lg font-bold text-navy-950 truncate">{pageTitle}</h1>
          </div>

          <div className="flex items-center space-x-2.5">
            <button
              onClick={() => setProfileModalOpen(true)}
              className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-800 text-xs font-semibold transition"
            >
              <UserCheck className="w-3.5 h-3.5 text-cyan-600" />
              <span className="hidden sm:inline">{profile.authenticated ? profile.name : 'Researcher Auth'}</span>
            </button>

            <a
              href="https://github.com/BKiran27/BloodEye"
              target="_blank"
              rel="noopener noreferrer"
              className="p-1.5 rounded-xl bg-navy-950 hover:bg-slate-800 text-white transition"
              aria-label="Open BloodEye GitHub Repository"
            >
              <Github className="w-4 h-4" />
            </a>
          </div>
        </header>

        <main className="flex-1 overflow-auto p-4 sm:p-6 lg:p-8 relative">
          <Outlet />

          {/* Clean Institutional Footer */}
          <footer className="mt-14 pt-6 border-t border-slate-200 max-w-7xl mx-auto text-xs text-slate-500 flex flex-col sm:flex-row items-center justify-between gap-4 no-print pb-4">
            <div className="flex items-center space-x-2 text-center sm:text-left">
              <ShieldCheck className="w-4 h-4 text-cyan-600 shrink-0" />
              <span>
                <strong>BloodEye</strong> — Experimental Research Platform. Not a certified medical device. Standard serology required before clinical care.
              </span>
            </div>
            <div className="flex items-center space-x-4 font-mono text-[11px]">
              <button onClick={() => setContactModalOpen(true)} className="hover:text-navy-950 underline">
                Contact & Ethics
              </button>
              <a
                href="https://github.com/BKiran27/BloodEye"
                target="_blank"
                rel="noopener noreferrer"
                className="hover:text-navy-950 flex items-center space-x-1"
              >
                <Github className="w-3.5 h-3.5" />
                <span>BKiran27/BloodEye</span>
              </a>
            </div>
          </footer>
        </main>
      </div>

      {/* Researcher Profile & Optional Backend API Modal */}
      {profileModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-navy-950/70 backdrop-blur-sm flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="profile-modal-title"
        >
          <div className="bg-white rounded-2xl max-w-md w-full p-6 shadow-2xl border border-slate-200 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h2 id="profile-modal-title" className="text-base font-bold text-navy-950 flex items-center space-x-2">
                <UserCheck className="w-4 h-4 text-cyan-600" />
                <span>Researcher Profile & API Endpoint</span>
              </h2>
              <button
                onClick={() => setProfileModalOpen(false)}
                className="p-1 rounded-lg text-slate-400 hover:text-slate-700"
                aria-label="Close modal"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleSaveProfile} className="space-y-3 text-xs">
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Researcher Name</label>
                <input
                  type="text"
                  required
                  value={formState.name}
                  onChange={(e) => setFormState({ ...formState, name: e.target.value })}
                  className="w-full px-3 py-2 rounded-xl border border-slate-300 focus:ring-2 focus:ring-cyan-500"
                />
              </div>
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Institutional Email</label>
                <input
                  type="email"
                  required
                  value={formState.email}
                  onChange={(e) => setFormState({ ...formState, email: e.target.value })}
                  className="w-full px-3 py-2 rounded-xl border border-slate-300 focus:ring-2 focus:ring-cyan-500"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-semibold text-slate-700 mb-1">Institution</label>
                  <input
                    type="text"
                    value={formState.institution}
                    onChange={(e) => setFormState({ ...formState, institution: e.target.value })}
                    className="w-full px-3 py-2 rounded-xl border border-slate-300 focus:ring-2 focus:ring-cyan-500"
                  />
                </div>
                <div>
                  <label className="block font-semibold text-slate-700 mb-1">Role</label>
                  <input
                    type="text"
                    value={formState.role}
                    onChange={(e) => setFormState({ ...formState, role: e.target.value })}
                    className="w-full px-3 py-2 rounded-xl border border-slate-300 focus:ring-2 focus:ring-cyan-500"
                  />
                </div>
              </div>
              <div className="pt-2 border-t border-slate-100">
                <label className="font-semibold text-slate-700 mb-1 flex items-center space-x-1">
                  <Server className="w-3.5 h-3.5 text-cyan-600" />
                  <span>FastAPI Backend Server URL (Optional)</span>
                </label>
                <input
                  type="url"
                  placeholder="http://localhost:8000"
                  value={formState.customApiUrl}
                  onChange={(e) => setFormState({ ...formState, customApiUrl: e.target.value })}
                  className="w-full px-3 py-2 rounded-xl border border-slate-300 font-mono focus:ring-2 focus:ring-cyan-500"
                />
                <p className="text-[11px] text-slate-500 mt-1">
                  Active Target: <code className="font-mono text-slate-700">{getActiveApiBaseUrl()}</code>. Leave blank to auto-detect localhost or run explicit offline client demo mode.
                </p>
              </div>

              <div className="flex items-center justify-between pt-3 border-t border-slate-100">
                {profile.authenticated ? (
                  <button
                    type="button"
                    onClick={() => {
                      const out = signOutResearcher();
                      setProfile(out);
                      setFormState(out);
                      setProfileModalOpen(false);
                    }}
                    className="px-3 py-2 rounded-xl text-rose-600 hover:bg-rose-50 font-semibold flex items-center space-x-1"
                  >
                    <LogOut className="w-3.5 h-3.5" />
                    <span>Sign Out</span>
                  </button>
                ) : (
                  <span />
                )}
                <div className="flex space-x-2">
                  <button
                    type="button"
                    onClick={() => setProfileModalOpen(false)}
                    className="px-4 py-2 rounded-xl text-slate-600 hover:bg-slate-100 font-semibold"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="px-4 py-2 rounded-xl bg-navy-950 hover:bg-slate-800 text-white font-bold"
                  >
                    Save Session
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Contact & Project Info Modal */}
      {contactModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-navy-950/70 backdrop-blur-sm flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="contact-modal-title"
        >
          <div className="bg-white rounded-2xl max-w-md w-full p-6 shadow-2xl border border-slate-200 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h2 id="contact-modal-title" className="text-base font-bold text-navy-950 flex items-center space-x-2">
                <Mail className="w-4 h-4 text-cyan-600" />
                <span>BloodEye Project & Privacy Information</span>
              </h2>
              <button
                onClick={() => setContactModalOpen(false)}
                className="p-1 rounded-lg text-slate-400 hover:text-slate-700"
                aria-label="Close modal"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-3 text-xs text-slate-600 leading-relaxed">
              <p>
                <strong>Project Lead:</strong> Basavakiran (<a href="https://github.com/BKiran27/BloodEye" target="_blank" rel="noopener noreferrer" className="text-cyan-700 underline">github.com/BKiran27/BloodEye</a>)
              </p>
              <p>
                <strong>Image Privacy Protection:</strong> In static browser demo mode, ocular and fingerprint images never leave your device. When connected to a self-hosted FastAPI backend, temporary uploads are processed without exposing API secrets.
              </p>
              <p className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-amber-900">
                <strong>Scientific Ethics Statement:</strong> BloodEye does not claim clinical equivalence to serological forward/reverse ABO and anti-D typing. Always confirm blood groups via certified laboratory testing.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
