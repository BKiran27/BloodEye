/**
 * Researcher Session, Profile & Optional Backend API Endpoint Store
 * Keeps personal preferences in browser localStorage with zero exposed secrets.
 */

export interface ResearcherProfile {
  name: string;
  email: string;
  institution: string;
  role: string;
  authenticated: boolean;
  customApiUrl: string;
}

const PROFILE_KEY = 'bloodeye_researcher_profile_v1';

const DEFAULT_PROFILE: ResearcherProfile = {
  name: 'Guest Researcher',
  email: 'researcher@bloodeye.org',
  institution: 'Investigational Oculomics Lab',
  role: 'Principal Investigator',
  authenticated: false,
  customApiUrl: '',
};

export function getResearcherProfile(): ResearcherProfile {
  try {
    const raw = localStorage.getItem(PROFILE_KEY);
    if (!raw) return DEFAULT_PROFILE;
    return { ...DEFAULT_PROFILE, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_PROFILE;
  }
}

export function saveResearcherProfile(profile: Partial<ResearcherProfile>): ResearcherProfile {
  const next = { ...getResearcherProfile(), ...profile };
  try {
    localStorage.setItem(PROFILE_KEY, JSON.stringify(next));
    window.dispatchEvent(new CustomEvent('bloodeye-profile-updated', { detail: next }));
  } catch {
    // Ignore storage restriction
  }
  return next;
}

export function signOutResearcher(): ResearcherProfile {
  return saveResearcherProfile({ authenticated: false, name: 'Guest Researcher' });
}
