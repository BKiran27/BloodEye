import axios from 'axios';
import { getResearcherProfile } from './researcherAuth';

const DEFAULT_API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: `${DEFAULT_API_URL}/api`,
  timeout: 4500,
  headers: {
    'Content-Type': 'application/json',
  },
});

api.interceptors.request.use((config) => {
  const profile = getResearcherProfile();
  if (profile.customApiUrl && profile.customApiUrl.trim().startsWith('http')) {
    const clean = profile.customApiUrl.trim().replace(/\/+$/, '');
    config.baseURL = `${clean}/api`;
  }
  return config;
});

export function getActiveApiBaseUrl(): string {
  const profile = getResearcherProfile();
  if (profile.customApiUrl && profile.customApiUrl.trim().startsWith('http')) {
    return profile.customApiUrl.trim().replace(/\/+$/, '');
  }
  return DEFAULT_API_URL;
}

export default api;
