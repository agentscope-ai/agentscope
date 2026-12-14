import { useQuery } from '@tanstack/react-query';
import { Search, X } from 'lucide-react';
import { useEffect, useState, type KeyboardEvent, type ReactNode } from 'react';

import { sessionApi, type SessionSearchResult } from '@/api/session';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { sessionSearchKey } from '@/hooks/useSessions';
import { useTranslation } from '@/i18n/useI18n';

interface Props {
	agentId?: string;
	todayIds: Set<string>;
	onSelect: (sessionId: string, messageId?: string) => void;
	children: ReactNode;
}

// Keep the confirmation card's window shortcuts out of the search controls.
function stopConfirmationKeys(event: KeyboardEvent) {
	if (event.key === 'Enter' || event.key === 'ArrowUp' || event.key === 'ArrowDown') {
		event.stopPropagation();
	}
}

function ResultRow({
	result,
	query,
	onSelect,
}: {
	result: SessionSearchResult;
	query: string;
	onSelect: Props['onSelect'];
}) {
	const { session_id, name, message } = result;
	return (
		<li>
			<button
				type="button"
				className="flex w-full flex-col gap-1 rounded-lg px-2 py-2 text-left hover:bg-sidebar-accent focus-visible:ring-2 focus-visible:ring-ring"
				onClick={() => onSelect(session_id, message?.message_id)}
			>
				<span className="w-full truncate text-sm">{name || session_id}</span>
				{message ? (
					<span className="line-clamp-3 break-all text-xs text-muted-foreground">
						{message.prefix}
						<mark className="rounded-sm bg-accent font-semibold text-accent-foreground">
							{message.match}
						</mark>
						{message.suffix}
					</span>
				) : (
					name &&
					!name.toLowerCase().includes(query.toLowerCase()) && (
						<span className="break-all font-mono text-xs text-muted-foreground">
							{session_id}
						</span>
					)
				)}
			</button>
		</li>
	);
}

export function SessionSearch({ agentId, todayIds, onSelect, children }: Props) {
	const { t } = useTranslation();
	const [input, setInput] = useState('');
	const keyword = input.trim();
	const [query, setQuery] = useState('');
	useEffect(() => {
		const timer = setTimeout(() => setQuery(keyword), 300);
		return () => clearTimeout(timer);
	}, [keyword]);
	const search = useQuery({
		queryKey: [...sessionSearchKey(agentId), query],
		queryFn: ({ signal }) => sessionApi.search(agentId!, query, { signal, silent: true }),
		enabled: !!agentId && !!query && keyword === query,
		staleTime: 0,
		retry: false,
	});

	return (
		<>
			{agentId && (
				<div className="relative mx-2 mb-2" onKeyDown={stopConfirmationKeys}>
					<Search
						aria-hidden
						className="pointer-events-none absolute left-2.5 top-2 size-4 text-muted-foreground"
					/>
					<Input
						aria-label={t('chat.session.search')}
						placeholder={t('chat.session.search')}
						className="px-8"
						maxLength={256}
						value={input}
						onChange={(event) => setInput(event.target.value)}
						onKeyDown={(event) => {
							if (event.key === 'Escape' && input) {
								event.stopPropagation();
								setInput('');
							}
						}}
					/>
					{input && (
						<Button
							type="button"
							variant="ghost"
							size="icon-xs"
							className="absolute right-1 top-1"
							aria-label={t('chat.session.clearSearch')}
							onClick={() => setInput('')}
						>
							<X />
						</Button>
					)}
				</div>
			)}
			<div
				className="no-scrollbar min-h-0 flex-1 overflow-y-auto"
				onKeyDown={keyword ? stopConfirmationKeys : undefined}
			>
				{!keyword ? (
					children
				) : query !== keyword || search.isPending ? (
					<p role="status" className="p-2 text-xs text-muted-foreground">
						{t('common.loading')}
					</p>
				) : search.isError ? (
					<div role="alert" className="p-2 text-xs">
						{t('chat.session.searchError')}
						<Button variant="ghost" size="sm" onClick={() => void search.refetch()}>
							{t('common.retry')}
						</Button>
					</div>
				) : search.data.length === 0 ? (
					<p role="status" className="p-2 text-xs text-muted-foreground">
						{t('chat.session.noMatches')}
					</p>
				) : (
					(['today', 'earlier'] as const).map((group) => {
						const rows = search.data.filter(
							(row) => todayIds.has(row.session_id) === (group === 'today'),
						);
						return (
							rows.length > 0 && (
								<section key={group} className="px-1">
									<h3 className="px-2 py-1 text-xs text-muted-foreground">
										{t(`chat.session.${group}`)}
									</h3>
									<ul className="space-y-1">
										{rows.map((row) => (
											<ResultRow
												key={row.session_id}
												result={row}
												query={query}
												onSelect={onSelect}
											/>
										))}
									</ul>
								</section>
							)
						);
					})
				)}
			</div>
		</>
	);
}
