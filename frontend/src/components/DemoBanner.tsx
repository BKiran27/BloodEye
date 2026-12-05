import React from 'react';
import { AlertTriangle, ServerOff } from 'lucide-react';

interface DemoBannerProps {
  mode?: 'offline_client' | 'illustrative_data';
}

export const DemoBanner: React.FC<DemoBannerProps> = ({ mode = 'illustrative_data' }) => {
  const isOfflineClient = mode === 'offline_client';

  return (
    <div
      role="status"
      aria-live="polite"
      className="bg-amber-50 border border-amber-300/80 border-l-4 border-l-amber-500 text-amber-950 p-4 mb-4 shadow-sm flex items-start rounded-xl"
    >
      {isOfflineClient ? (
        <ServerOff className="w-5 h-5 mr-3 mt-0.5 flex-shrink-0 text-amber-600" />
      ) : (
        <AlertTriangle className="w-5 h-5 mr-3 mt-0.5 flex-shrink-0 text-amber-600" />
      )}
      <div className="text-xs sm:text-sm leading-relaxed">
        <p className="font-bold text-amber-950">
          {isOfflineClient
            ? 'Explicit Demo Mode Active — Backend API Offline'
            : 'Illustrative Demonstration Data Notice'}
        </p>
        <p className="mt-0.5 text-amber-900">
          {isOfflineClient
            ? 'The FastAPI backend server is unreachable from this static session. Inference is executing in local browser demo mode using synthetic-benchmark neural weights for exploratory research only — NOT a clinically validated diagnosis.'
            : 'Dataset/cohort summary figures labeled "Illustrative Demo" are static sample placeholders displayed when live backend records are unavailable, and do not represent clinical trials.'}
        </p>
      </div>
    </div>
  );
};
