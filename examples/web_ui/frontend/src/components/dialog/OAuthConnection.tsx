import { useQueryClient } from '@tanstack/react-query';
import { ExternalLink, Loader2, RefreshCw, Unplug, Trash2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { toast } from 'sonner';

import { ApiError, getBaseUrl, getUserId } from '@/api/client';
import {
	catalogErrorKey,
	connectionState,
	resetOAuthModels,
	oauthApi,
	oauthProviders,
	type OAuthType,
	useOAuthStatus,
	useOAuthMode,
	useOAuthModels,
} from '@/api/oauth';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { AVAILABLE_MODELS_KEY } from '@/hooks/useAvailableModels';
import { useTranslation } from '@/i18n/useI18n';

interface Props {
	provider: OAuthType;
	credentialId?: string;
	onCreate?: () => void;
	onChange?: (id?: string) => void;
}

export function OAuthConnection({ provider, credentialId, onCreate, onChange }: Props) {
	const info = oauthProviders[provider];
	const { t } = useTranslation();
	const mode = useOAuthMode();
	const [id, setId] = useState(credentialId);
	const [name, setName] = useState<string>(info.label);
	const [busy, setBusy] = useState(false);
	const [notice, setNotice] = useState('');
	const [link, setLink] = useState('');
	const [expected, setExpected] = useState('');
	const input = useRef<HTMLInputElement>(null);
	const cache = useQueryClient();
	const status = useOAuthStatus(id);
	const attempt = status.data?.attempt;
	const active = attempt?.phase === 'waiting' || attempt?.phase === 'committing';
	const connected = status.data?.connection === 'connected';
	const needsNewProfile = status.data?.new_profile_required;
	const catalog = useOAuthModels(id ?? '', 'manual');
	const [now, setNow] = useState(Date.now);
	const manual = mode === 'manual_callback';
	const finish = useRef('');

	async function refreshList(next?: string) {
		await cache.invalidateQueries({
			queryKey: [...AVAILABLE_MODELS_KEY, getBaseUrl(), getUserId()],
		});
		onChange?.(next);
	}

	useEffect(() => {
		if (!active) return;
		const timer = setInterval(() => setNow(Date.now()), 1000);
		return () => clearInterval(timer);
	}, [active]);

	useEffect(() => {
		if (!attempt || active || attempt.attempt_id !== expected || finish.current === expected)
			return;
		finish.current = expected;
		setLink('');
		if (attempt.phase === 'succeeded' && connected && provider === 'openai_oauth_credential') {
			const key = ['chatgpt-welcome', getBaseUrl(), getUserId()].join(':');
			if (!localStorage.getItem(key)) {
				toast.success(t('oauth.welcome'), { duration: 10000 });
				localStorage.setItem(key, '1');
			}
		}
		if (id && attempt.phase === 'succeeded') void resetOAuthModels(cache, id);
	}, [attempt, active, expected, connected, t, cache, id, provider]);

	async function run(action: () => Promise<void>) {
		setBusy(true);
		setNotice('');
		try {
			await action();
		} catch (error) {
			const code = error instanceof ApiError ? error.code : '';
			setNotice(
				t(
					code === 'invalid_callback'
						? 'oauth.invalid'
						: code === 'credential_busy' || code === 'login_busy'
							? 'oauth.busy'
							: 'oauth.error',
				),
			);
			if (id) void status.refetch();
		} finally {
			setBusy(false);
		}
	}

	function start() {
		const tab = manual ? window.open('about:blank', '_blank') : null;
		if (tab) tab.opener = null;
		void run(async () => {
			try {
				const result = await oauthApi.start(
					id ? { credential_id: id } : { name: name.trim(), provider },
				);
				setId(result.credential_id);
				setExpected(result.attempt_id);
				setNow(Date.now());
				if (result.authorization_url) {
					const url = new URL(result.authorization_url);
					if (
						url.username ||
						url.password ||
						url.origin + url.pathname !== info.authorize
					)
						throw new Error();
					setLink(url.href);
					if (tab && !tab.closed) {
						const anchor = tab.document.createElement('a');
						anchor.href = url.href;
						anchor.rel = 'noreferrer';
						anchor.click();
					}
				} else tab?.close();
				if (id === result.credential_id) await status.refetch();
				else await refreshList(result.credential_id);
			} catch (e) {
				tab?.close();
				throw e;
			}
		});
	}

	function submit() {
		if (!id || !attempt || !input.current) return;
		const value = input.current.value.trim();
		input.current.value = '';
		if (!value) {
			setNotice(t('oauth.invalid'));
			return;
		}
		void run(async () => {
			await oauthApi.submit(id, attempt.attempt_id, value);
			setLink('');
			await status.refetch();
		});
	}

	if (mode === 'disabled') return <p>{t('oauth.disabled')}</p>;
	return (
		<div className="flex min-w-0 flex-col gap-4 text-sm">
			{!id && (
				<label className="grid gap-1.5 font-medium">
					{t('oauth.name')}
					<Input value={name} maxLength={100} onChange={(e) => setName(e.target.value)} />
				</label>
			)}
			<div className="space-y-2 rounded-xl bg-muted/50 p-4 leading-relaxed">
				<p>{t(info.usage)}</p>
				{needsNewProfile && <p>{t('oauth.routerReconnect')}</p>}
				{manual && <p className="break-all font-medium">{location.origin}</p>}
				<a
					className="inline-flex items-center gap-1 underline underline-offset-4"
					href={info.manage}
					target="_blank"
					rel="noreferrer"
				>
					{t(info.manageLabel)}
					<ExternalLink className="size-3.5" />
				</a>
			</div>
			<div role="status" className="space-y-2 break-words">
				{id && (
					<p className="font-medium">
						{status.data
							? t('oauth.' + connectionState(status.data))
							: status.isError
								? t('oauth.unavailable')
								: t('common.loading')}{' '}
						· {status.data?.account_hint ?? id.slice(0, 8)}
					</p>
				)}
				{attempt?.phase === 'failed' && (
					<p>
						{t(
							attempt.error_code === 'access_denied'
								? 'oauth.denied'
								: attempt.error_code === 'identity_rejected'
									? 'oauth.identity'
									: 'oauth.error',
						)}
					</p>
				)}
				{attempt?.phase === 'expired' && <p>{t('oauth.expired')}</p>}
				{expected && status.data && attempt?.attempt_id !== expected && (
					<p>{t('oauth.unknown')}</p>
				)}
				{notice && <p className="text-destructive">{notice}</p>}
			</div>
			{id && attempt && active ? (
				<div className="grid gap-3">
					{attempt.phase === 'committing' ? (
						<p className="flex items-center gap-2">
							<Loader2 className="size-4 animate-spin" />
							{t('oauth.committing')}
						</p>
					) : (
						<>
							<p>
								{t(manual ? 'oauth.manual' : 'oauth.local')} ·{' '}
								{Math.max(0, Math.ceil(attempt.expires_at - now / 1000))} s
							</p>
							{manual && (
								<>
									{link && attempt.attempt_id === expected && (
										<a
											className="underline"
											href={link}
											target="_blank"
											rel="noreferrer"
										>
											{t('oauth.open')}
										</a>
									)}
									<label className="grid gap-2">
										{t('oauth.callback')}
										<Input
											key={attempt.attempt_id}
											type="password"
											autoComplete="off"
											spellCheck={false}
											ref={input}
											placeholder="http://127.0.0.1:…/auth/callback?…"
										/>
									</label>
									<p className="text-xs leading-relaxed text-muted-foreground">
										{t('oauth.warning')}
									</p>
									<Button disabled={busy} onClick={submit}>
										{t('oauth.submit')}
									</Button>
								</>
							)}
							<Button
								variant="outline"
								disabled={busy}
								onClick={() =>
									void run(async () => {
										await oauthApi.cancel(id, attempt.attempt_id);
										setLink('');
										await status.refetch();
									})
								}
							>
								{t('common.cancel')}
							</Button>
						</>
					)}
				</div>
			) : (
				<div className="flex flex-wrap gap-2">
					{!connected && (
						<Button
							disabled={busy || !name.trim() || (!!id && status.isPending)}
							onClick={needsNewProfile && onCreate ? onCreate : start}
						>
							{busy && <Loader2 className="size-4 animate-spin" />}
							{needsNewProfile
								? t('oauth.newConnection')
								: t('oauth.continue', { provider: info.label })}
						</Button>
					)}
					{id && connected && (
						<Button
							variant="outline"
							disabled={busy || catalog.isFetching}
							onClick={() => void catalog.refetch()}
						>
							<RefreshCw />
							{t('oauth.models')}
						</Button>
					)}
					{id && status.data && status.data.connection !== 'disconnected' && (
						<Button
							variant="outline"
							disabled={busy}
							onClick={() =>
								void run(async () => {
									if (
										!window.confirm(
											t(
												provider === 'openrouter_oauth_credential'
													? 'oauth.confirmRouterLogout'
													: 'oauth.confirmLogout',
											),
										)
									)
										return;
									const result = await oauthApi.logout(id);
									if (!result.revocation_confirmed)
										setNotice(t('oauth.unconfirmed', { provider: info.label }));
									setExpected('');
									await Promise.all([
										status.refetch(),
										resetOAuthModels(cache, id),
									]);
								})
							}
						>
							<Unplug />
							{t('oauth.logout')}
						</Button>
					)}
					{id && status.data?.connection === 'disconnected' && (
						<Button
							variant="ghost"
							disabled={busy}
							onClick={() =>
								void run(async () => {
									if (!window.confirm(t('oauth.confirmRemove'))) return;
									const result = await oauthApi.remove(id);
									if (!result.revocation_confirmed)
										toast.warning(
											t('oauth.unconfirmed', { provider: info.label }),
										);
									setId(undefined);
									setExpected('');
									await resetOAuthModels(cache, id);
									await refreshList();
								})
							}
						>
							<Trash2 />
							{t('oauth.remove')}
						</Button>
					)}
					{id && status.isError && (
						<Button variant="outline" onClick={() => void status.refetch()}>
							{t('oauth.retry')}
						</Button>
					)}
				</div>
			)}
			{connected && !active && catalog.isError && <p>{t(catalogErrorKey(catalog.error))}</p>}
			{connected && !active && !catalog.isError && catalog.data && (
				<div className="divide-y">
					{catalog.data.models.length === 0 && t('oauth.empty')}
					{catalog.data.models.map((m) => (
						<p className="break-words py-2" key={m.name}>
							{m.label}
						</p>
					))}
				</div>
			)}
		</div>
	);
}
