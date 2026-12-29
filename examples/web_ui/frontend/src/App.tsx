import { QueryClientProvider } from '@tanstack/react-query';
import { Onborda, OnbordaProvider } from 'onborda';
import { useEffect, useMemo } from 'react';
import { createBrowserRouter, Navigate, RouterProvider } from 'react-router-dom';
import { Toaster } from 'sonner';

import { MCPHubPage } from './pages/mcp';
import { SkillHubPage } from './pages/skill';
import { gatewayMode, getBaseUrl, getUserId } from '@/api/client';
import { RouteError } from '@/components/error/RouteError';
import { AppLayout } from '@/components/layout/AppLayout';
import { buildChatTour } from '@/components/tour/chatTourSteps';
import { TourCard } from '@/components/tour/TourCard';
import { UploadProvider } from '@/context/UploadContext';
import { subscribeToVoiceProfileChanges } from '@/hooks/useVoiceProfiles';
import { useTranslation } from '@/i18n/useI18n';
import { queryClient } from '@/lib/query-client';
import { ChannelPage } from '@/pages/channel';
import { ChatPage } from '@/pages/chat';
import { CredentialPage } from '@/pages/credential';
import { KnowledgePage } from '@/pages/knowledge';
import { SchedulePage } from '@/pages/schedule';
import { SetupPage } from '@/pages/setup';
import { VoiceProfilePage } from '@/pages/voice-profile';

function SetupPageRoute() {
	return (
		<>
			<div className="h-screen">
				<SetupPage />
			</div>
			<Toaster richColors position="top-right" />
		</>
	);
}

const router = createBrowserRouter([
	{
		element: <AppLayout />,
		errorElement: <RouteError />,
		children: [
			{
				// Content-level boundary: a crash in a page replaces only
				// the Outlet area, so AppLayout (the icon rail / nav) stays
				// usable. The parent route keeps its own errorElement as a
				// last-resort catch-all for AppLayout/AppSidebar crashes.
				errorElement: <RouteError />,
				children: [
					{ path: '/', element: <Navigate to="/chat" replace /> },
					{
						path: '/chat/:agentId?/:sessionId?/:memberId?',
						element: <ChatPage />,
					},
					{ path: '/schedule', element: <SchedulePage /> },
					{ path: '/channel', element: <ChannelPage /> },
					{ path: '/credential', element: <CredentialPage /> },
					{ path: '/mcp', element: <MCPHubPage /> },
					{ path: '/mcp/:hubId', element: <MCPHubPage /> },
					{ path: '/skill', element: <SkillHubPage /> },
					{ path: '/skill/:hubId', element: <SkillHubPage /> },
					{ path: '/knowledge', element: <KnowledgePage /> },
					{ path: '/knowledge/:kbId', element: <KnowledgePage /> },
					{ path: '/voice-profile', element: <VoiceProfilePage /> },
				],
			},
		],
	},
	{
		path: '/setup',
		element: gatewayMode ? <Navigate to="/" replace /> : <SetupPageRoute />,
		errorElement: <RouteError />,
	},
]);

function App() {
	const { t } = useTranslation();
	const tours = useMemo(() => [buildChatTour(t)], [t]);
	useEffect(subscribeToVoiceProfileChanges, []);
	useEffect(() => {
		if (gatewayMode) return;
		function checkProfile(event: StorageEvent | PageTransitionEvent) {
			if (event instanceof StorageEvent && event.key !== null) {
				if (event.key !== 'server_url' && event.key !== 'username') return;
			}
			if (
				getBaseUrl() !== (localStorage.getItem('server_url') ?? '') ||
				getUserId() !== (localStorage.getItem('username') ?? '')
			) {
				window.location.replace('/');
			}
		}
		window.addEventListener('storage', checkProfile);
		window.addEventListener('pageshow', checkProfile);
		return () => {
			window.removeEventListener('storage', checkProfile);
			window.removeEventListener('pageshow', checkProfile);
		};
	}, []);

	if (!getBaseUrl()) {
		return <SetupPage />;
	}

	return (
		<QueryClientProvider client={queryClient}>
			<OnbordaProvider>
				<Onborda
					steps={tours}
					cardComponent={TourCard}
					shadowOpacity="0.6"
					cardTransition={{ type: 'spring', duration: 0.4 }}
				>
					<UploadProvider>
						<RouterProvider router={router} />
					</UploadProvider>
					<Toaster richColors position="top-right" />
				</Onborda>
			</OnbordaProvider>
		</QueryClientProvider>
	);
}

export default App;
