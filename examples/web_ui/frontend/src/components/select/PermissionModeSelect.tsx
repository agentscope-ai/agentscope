import { ChevronDown, UserRoundKey } from 'lucide-react';

import type { PermissionConstraints, PermissionMode } from '@/api/types';
import { Button } from '@/components/ui/button';
import {
	DropdownMenu,
	DropdownMenuCheckboxItem,
	DropdownMenuContent,
	DropdownMenuGroup,
	DropdownMenuItem,
	DropdownMenuLabel,
	DropdownMenuSeparator,
	DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import { useTranslation } from '@/i18n/useI18n.ts';
import { cn } from '@/lib/utils.ts';

const PERMISSION_MODES: PermissionMode[] = ['ask', 'auto', 'bypass'];

interface Props extends Omit<React.ComponentPropsWithoutRef<typeof Button>, 'onChange' | 'value'> {
	className?: string;
	value?: PermissionMode;
	disabled?: boolean;
	onChange?: (value: PermissionMode) => void;
	constraints?: PermissionConstraints;
	onConstraintsChange?: (updates: PermissionConstraints) => void;
	unattended?: boolean;
}

export function PermissionModeSelect({
	className,
	value,
	disabled,
	onChange,
	constraints,
	onConstraintsChange,
	unattended = false,
	...props
}: Props) {
	const { t } = useTranslation();

	const cannotAsk = unattended || constraints?.interactive === false;
	const modeKey = (mode: PermissionMode) =>
		mode === 'ask' && cannotAsk ? 'ask-unattended' : mode;
	const displayLabel = value
		? t(`permission-mode.${modeKey(value)}`)
		: t('permission-mode.placeholder');

	const options = [
		{ field: 'read_only', label: 'read-only', inactive: false },
		{
			field: 'allow_workspace_edits',
			label: 'workspace-edits',
			inactive: constraints?.read_only,
		},
		{ field: 'interactive', label: 'interactive', inactive: value === 'bypass' },
	] as const;

	return (
		<DropdownMenu>
			<DropdownMenuTrigger asChild>
				<Button
					variant="outline"
					size="sm"
					className={cn('justify-between gap-1 font-normal', className)}
					disabled={disabled}
					tooltip={t('permission-mode.trigger-tooltip')}
					{...props}
				>
					<div className="flex flex-row items-center gap-x-2">
						<UserRoundKey />
						<span className="truncate">{displayLabel}</span>
					</div>
					<ChevronDown className="size-3.5 text-muted-foreground" />
				</Button>
			</DropdownMenuTrigger>
			<DropdownMenuContent
				align="start"
				className="w-max min-w-48 max-w-(--radix-dropdown-menu-content-available-width)"
			>
				<DropdownMenuGroup>
					<DropdownMenuLabel>{t('permission-mode.label')}</DropdownMenuLabel>
					{PERMISSION_MODES.map((mode) => (
						<Tooltip key={mode}>
							<TooltipTrigger asChild>
								<DropdownMenuItem onSelect={() => onChange?.(mode)}>
									{t(`permission-mode.${modeKey(mode)}`)}
								</DropdownMenuItem>
							</TooltipTrigger>
							<TooltipContent side="right">
								{t(`permission-mode.${modeKey(mode)}-tooltip`)}
							</TooltipContent>
						</Tooltip>
					))}
				</DropdownMenuGroup>
				{onConstraintsChange && (
					<>
						<DropdownMenuSeparator />
						<DropdownMenuLabel>{t('permission-mode.constraints')}</DropdownMenuLabel>
						{options.map(({ field, label, inactive }) => {
							if (unattended && field === 'interactive') return null;
							const checked = constraints?.[field] ?? field === 'interactive';
							return (
								<Tooltip key={field}>
									<TooltipTrigger asChild>
										<DropdownMenuCheckboxItem
											className="data-disabled:pointer-events-auto"
											checked={!inactive && checked}
											disabled={disabled || inactive}
											onCheckedChange={(next) =>
												onConstraintsChange({ [field]: next })
											}
										>
											{t(`permission-mode.${label}`)}
										</DropdownMenuCheckboxItem>
									</TooltipTrigger>
									<TooltipContent side="right">
										{t(
											`permission-mode.${label}${inactive ? '-disabled' : ''}-tooltip`,
										)}
									</TooltipContent>
								</Tooltip>
							);
						})}
					</>
				)}
			</DropdownMenuContent>
		</DropdownMenu>
	);
}
