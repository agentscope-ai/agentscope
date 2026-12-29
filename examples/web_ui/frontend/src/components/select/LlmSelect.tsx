import { ChevronDown, PlusCircle, Ban } from 'lucide-react';
import { useState } from 'react';

import type { ChatModelConfig } from '@/api';
import { oauthType, useOAuthModels, useOAuthMode } from '@/api/oauth';
import { Button } from '@/components/ui/button';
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
import { useAvailableModels } from '@/hooks/useAvailableModels';
import { useTranslation } from '@/i18n/useI18n.ts';
import { cn } from '@/lib/utils';
import { credentialLabel } from '@/utils/common';

function OAuthChoices({
	id,
	label,
	select,
}: {
	id: string;
	label: string;
	select: (slug: string) => void;
}) {
	const { t } = useTranslation();
	const query = useOAuthModels(id, true);
	return (
		<DropdownMenuGroup>
			<DropdownMenuLabel className="break-words">ChatGPT · {label}</DropdownMenuLabel>
			{query.isPending ? (
				<DropdownMenuItem disabled>{t('common.loading')}</DropdownMenuItem>
			) : query.isError ? (
				<DropdownMenuItem
					onSelect={(e) => {
						e.preventDefault();
						void query.refetch();
					}}
				>
					{t('oauth.catalogError')} · {t('oauth.retry')}
				</DropdownMenuItem>
			) : query.data.models.length === 0 ? (
				<DropdownMenuItem disabled>{t('oauth.empty')}</DropdownMenuItem>
			) : (
				query.data.models.map((m) => (
					<DropdownMenuItem key={m.name} onSelect={() => select(m.name)}>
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
	clearLabel,
	className,
	...props
}: Props) {
	const { groups, loading } = useAvailableModels();
	const [open, setOpen] = useState(false);
	const mode = useOAuthMode();
	const accounts = allowOAuth && mode !== 'disabled' ? (groups[oauthType] ?? []) : [];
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
		if (value.type === oauthType) {
			const found = accounts.find(({ credential }) => credential.id === value.credential_id);
			return [
				'ChatGPT',
				found ? credentialLabel(found.credential) : value.credential_id.slice(0, 8),
				value.model,
			].join(' · ');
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
					accounts.map(({ credential }) => (
						<OAuthChoices
							key={credential.id}
							id={credential.id}
							label={credentialLabel(credential)}
							select={(slug) =>
								handleSelect(oauthType, credential.id, slug, 'openai_response')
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
				<DropdownMenuItem onSelect={onAddCredential}>
					<PlusCircle className="size-4" />
					<span>{t('llm-select.addCredential')}</span>
				</DropdownMenuItem>
			</DropdownMenuContent>
		</DropdownMenu>
	);
}
