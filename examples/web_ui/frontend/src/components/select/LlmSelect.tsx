import { ChevronDown, PlusCircle, Ban } from 'lucide-react';
import { useEffect, useState } from 'react';

import { credentialApi, type ChatModelConfig, type CredentialView } from '@/api';
import {
	catalogErrorKey,
	connectionState,
	isOAuth,
	oauthProviders,
	useOAuthModels,
	useOAuthMode,
	useOAuthStatus,
} from '@/api/oauth';
import { Button } from '@/components/ui/button';
import {
	Dialog,
	DialogContent,
	DialogDescription,
	DialogFooter,
	DialogHeader,
	DialogTitle,
} from '@/components/ui/dialog';
import {
	DropdownMenu,
	DropdownMenuContent,
	DropdownMenuGroup,
	DropdownMenuItem,
	DropdownMenuLabel,
	DropdownMenuPortal,
	DropdownMenuSeparator,
	DropdownMenuSub,
	DropdownMenuSubContent,
	DropdownMenuSubTrigger,
	DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Field, FieldGroup, FieldLabel } from '@/components/ui/field';
import { Input } from '@/components/ui/input';
import {
	Select,
	SelectContent,
	SelectItem,
	SelectTrigger,
	SelectValue,
} from '@/components/ui/select';
import { useAvailableModels } from '@/hooks/useAvailableModels';
import { useTranslation } from '@/i18n/useI18n.ts';
import { cn } from '@/lib/utils';
import { credentialLabel } from '@/utils/common';

function OAuthChoices({
	requireTools,
	id,
	label,
	select,
}: {
	requireTools?: boolean;
	id: string;
	label: string;
	select: (slug: string, modelClass: string) => void;
}) {
	const { t } = useTranslation();
	const status = useOAuthStatus(id, true);
	const state = status.data && !status.isError ? connectionState(status.data) : undefined;
	const ready = state === 'connected';
	const query = useOAuthModels(id, ready ? 'auto' : 'disabled');
	const models =
		query.data?.models.filter((m) => !requireTools || m.supports_tools !== false) ?? [];
	return (
		<DropdownMenuGroup>
			<DropdownMenuLabel className="break-words">{label}</DropdownMenuLabel>
			{!ready ? (
				<DropdownMenuItem disabled>
					{t(status.isPending ? 'common.loading' : 'oauth.' + (state ?? 'unavailable'))}
				</DropdownMenuItem>
			) : query.isPending ? (
				<DropdownMenuItem disabled>{t('common.loading')}</DropdownMenuItem>
			) : query.isError ? (
				<DropdownMenuItem
					onSelect={(e) => {
						e.preventDefault();
						void query.refetch();
					}}
				>
					{t(catalogErrorKey(query.error))} · {t('oauth.retry')}
				</DropdownMenuItem>
			) : models.length === 0 ? (
				<DropdownMenuItem disabled>{t('oauth.empty')}</DropdownMenuItem>
			) : (
				models.map((m) => (
					<DropdownMenuItem key={m.name} onSelect={() => select(m.name, m.model_class)}>
						{m.label}
					</DropdownMenuItem>
				))
			)}
		</DropdownMenuGroup>
	);
}

interface Props extends Omit<React.ComponentPropsWithoutRef<typeof Button>, 'onChange' | 'value'> {
	value?: ChatModelConfig | null;
	/**
	 * Called when the user selects a model, or — when `allowClear` is true —
	 * clears the selection (in which case `null` is emitted).
	 */
	onChange?: (value: ChatModelConfig | null) => void;
	onAddCredential?: () => void;
	allowOAuth?: boolean;
	requireTools?: boolean;
	/** Override the trigger label shown when no model is selected. */
	placeholder?: string;
	/**
	 * When true, append a "clear selection" item to the dropdown that emits
	 * `null` via `onChange`. Used by the fallback selector.
	 */
	allowClear?: boolean;
	/** Override the label of the "clear selection" item. */
	clearLabel?: string;
}

export function LlmSelect({
	value,
	onChange,
	onAddCredential,
	placeholder,
	allowClear = false,
	allowOAuth = false,
	requireTools,
	clearLabel,
	className,
	...props
}: Props) {
	const { groups, loading } = useAvailableModels();
	const [open, setOpen] = useState(false);
	const [customOpen, setCustomOpen] = useState(false);
	const [customCredentials, setCustomCredentials] = useState<CredentialView[]>([]);
	const [customCredentialId, setCustomCredentialId] = useState('');
	const [customModelName, setCustomModelName] = useState('');
	const mode = useOAuthMode();

	useEffect(() => {
		if (!customOpen) return;
		setCustomModelName('');
		credentialApi
			.list()
			.then((res) => {
				const usable = res.credentials.filter(
					(c) => typeof c.data.type === 'string' && !isOAuth(c.data.type as string),
				);
				setCustomCredentials(usable);
				setCustomCredentialId((prev) =>
					usable.some((c) => c.id === prev) ? prev : (usable[0]?.id ?? ''),
				);
			})
			.catch(() => setCustomCredentials([]));
	}, [customOpen]);

	const submitCustomModel = () => {
		const credential = customCredentials.find((c) => c.id === customCredentialId);
		const model = customModelName.trim();
		if (!credential || !model) return;
		onChange?.({
			type: credential.data.type as string,
			credential_id: credential.id,
			model,
			model_class: '',
			parameters: {},
		});
		setCustomOpen(false);
	};
	const accounts =
		allowOAuth && mode !== 'disabled'
			? Object.keys(groups)
					.filter(isOAuth)
					.flatMap((type) => {
						const provider = oauthProviders[type].label;
						const peers = groups[type].map(({ credential }) => credential);
						return peers.map((credential) => {
							const name = credentialLabel(credential, peers);
							const label =
								credential.data.name === provider
									? name
									: [provider, name].join(' · ');
							return { type, credential, label };
						});
					})
			: [];
	const { t } = useTranslation();
	// Credentials whose model list failed to load come back with an empty
	// `models` array; drop them so they don't render empty submenus
	const groupEntries = Object.entries(groups)
		.map(([type, items]) => [type, items.filter((i) => i.models.length > 0)] as const)
		.filter(([, usable]) => usable.length > 0);
	const hasOptions = groupEntries.length > 0 || accounts.length > 0;

	const handleSelect = (
		type: string,
		credentialId: string,
		model: string,
		modelClass: string,
	) => {
		onChange?.({
			type,
			credential_id: credentialId,
			model,
			model_class: modelClass,
			parameters: {},
		});
	};

	const displayLabel = (() => {
		if (!value?.model) {
			return loading ? t('llm-select.loading') : (placeholder ?? t('llm-select.placeholder'));
		}
		if (isOAuth(value.type)) {
			const found = accounts.find(({ credential }) => credential.id === value.credential_id);
			const label =
				found?.label ??
				[oauthProviders[value.type].label, value.credential_id.slice(0, 8)].join(' · ');
			return [label, value.model].join(' · ');
		}
		const items = groups[value.type];
		if (items) {
			for (const { models } of items) {
				const card = models.find(
					(m) =>
						m.name === value.model &&
						(!value.model_class || m.model_class === value.model_class),
				);
				if (card) return card.label;
			}
		}
		return value.model;
	})();

	return (
		<DropdownMenu onOpenChange={setOpen}>
			<DropdownMenuTrigger asChild>
				<Button
					variant="outline"
					size="sm"
					className={cn('justify-between gap-1 font-normal', className)}
					{...props}
				>
					<span className="truncate">{displayLabel}</span>
					<ChevronDown className="size-3.5 text-muted-foreground" />
				</Button>
			</DropdownMenuTrigger>
			<DropdownMenuContent align="start" className="min-w-48 max-h-72 overflow-y-auto">
				{open &&
					accounts.map(({ credential, type, label }) => (
						<OAuthChoices
							requireTools={requireTools}
							key={credential.id}
							id={credential.id}
							label={label}
							select={(slug, modelClass) =>
								handleSelect(type, credential.id, slug, modelClass)
							}
						/>
					))}
				{!loading && !hasOptions ? (
					<div className="px-2 py-3 text-center text-sm text-muted-foreground">
						<p className="font-medium">{t('llm-select.empty.title')}</p>
						<p className="text-xs mt-1">{t('llm-select.empty.description')}</p>
					</div>
				) : (
					groupEntries.map(([type, usable], idx) => {
						const isSingle = usable.length === 1;
						return (
							<DropdownMenuGroup key={type}>
								{idx > 0 && <DropdownMenuSeparator />}
								<DropdownMenuLabel>
									{type.replace(/_credential$/, '')}
								</DropdownMenuLabel>
								{isSingle
									? usable[0].models.map((m) => (
											<DropdownMenuItem
												key={`${m.model_class}:${m.name}`}
												onSelect={() =>
													handleSelect(
														type,
														usable[0].credential.id,
														m.name,
														m.model_class,
													)
												}
											>
												{m.label}
											</DropdownMenuItem>
										))
									: usable.map(({ credential, models }) => (
											<DropdownMenuSub key={credential.id}>
												<DropdownMenuSubTrigger>
													{credentialLabel(credential)}
												</DropdownMenuSubTrigger>
												<DropdownMenuPortal>
													<DropdownMenuSubContent className="max-h-60 overflow-y-auto">
														{models.map((m) => (
															<DropdownMenuItem
																key={`${m.model_class}:${m.name}`}
																onSelect={() =>
																	handleSelect(
																		type,
																		credential.id,
																		m.name,
																		m.model_class,
																	)
																}
															>
																{m.label}
															</DropdownMenuItem>
														))}
													</DropdownMenuSubContent>
												</DropdownMenuPortal>
											</DropdownMenuSub>
										))}
							</DropdownMenuGroup>
						);
					})
				)}
				<DropdownMenuSeparator />
				{allowClear && (
					<DropdownMenuItem onSelect={() => onChange?.(null)} disabled={!value}>
						<Ban className="size-4" />
						<span>{clearLabel ?? t('llm-select.clear')}</span>
					</DropdownMenuItem>
				)}
				<DropdownMenuItem onSelect={() => setCustomOpen(true)}>
					<PlusCircle className="size-4" />
					<span>{t('llm-select.customModel')}</span>
				</DropdownMenuItem>
				<DropdownMenuItem onSelect={onAddCredential}>
					<PlusCircle className="size-4" />
					<span>{t('llm-select.addCredential')}</span>
				</DropdownMenuItem>
			</DropdownMenuContent>
			<Dialog open={customOpen} onOpenChange={setCustomOpen}>
				<DialogContent className="!w-[min(460px,94vw)] !max-w-[460px]">
					<DialogHeader>
						<DialogTitle>{t('llm-select.customModel')}</DialogTitle>
						<DialogDescription>
							{t('llm-select.customModelDescription')}
						</DialogDescription>
					</DialogHeader>
					<FieldGroup>
						<Field>
							<FieldLabel>{t('llm-select.customModelCredential')}</FieldLabel>
							<Select
								value={customCredentialId}
								onValueChange={setCustomCredentialId}
							>
								<SelectTrigger>
									<SelectValue
										placeholder={t(
											'llm-select.customModelCredentialPlaceholder',
										)}
									/>
								</SelectTrigger>
								<SelectContent>
									{customCredentials.map((credential) => (
										<SelectItem key={credential.id} value={credential.id}>
											{(credential.data.name as string | undefined) ??
												credential.id}
										</SelectItem>
									))}
								</SelectContent>
							</Select>
						</Field>
						<Field>
							<FieldLabel>{t('llm-select.customModelName')}</FieldLabel>
							<Input
								value={customModelName}
								onChange={(e) => setCustomModelName(e.target.value)}
								placeholder={t('llm-select.customModelPlaceholder')}
								onKeyDown={(e) => {
									if (e.key === 'Enter') submitCustomModel();
								}}
							/>
						</Field>
					</FieldGroup>
					<DialogFooter>
						<Button variant="ghost" onClick={() => setCustomOpen(false)}>
							{t('common.cancel')}
						</Button>
						<Button
							onClick={submitCustomModel}
							disabled={!customCredentialId || !customModelName.trim()}
						>
							{t('common.save')}
						</Button>
					</DialogFooter>
				</DialogContent>
			</Dialog>
		</DropdownMenu>
	);
}
