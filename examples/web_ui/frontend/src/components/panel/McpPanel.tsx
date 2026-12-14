import {
	ChevronRight,
	CircleOff,
	PlusCircle,
	RefreshCw,
	Search,
	SearchX,
	Trash,
	TriangleAlert,
	Unplug,
} from 'lucide-react';
import { useLayoutEffect, useRef, useState } from 'react';

import type { MCPClient, MCPView, ToolInfo } from '@/api';
import { AddMCPDialog } from '@/components/dialog/AddMCPDialog.tsx';
import { DeleteDialog } from '@/components/dialog/DeleteDialog.tsx';
import { McpToolParameters } from '@/components/panel/McpToolParameters';
import { PanelEmpty } from '@/components/panel/PanelEmpty';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert.tsx';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar.tsx';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import {
	Collapsible,
	CollapsibleContent,
	CollapsibleTrigger,
} from '@/components/ui/collapsible.tsx';
import { InputGroup, InputGroupAddon, InputGroupInput } from '@/components/ui/input-group';
import {
	Item,
	ItemActions,
	ItemContent,
	ItemDescription,
	ItemFooter,
	ItemMedia,
	ItemTitle,
} from '@/components/ui/item';
import { LazyDetails } from '@/components/ui/lazy-details';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Skeleton } from '@/components/ui/skeleton';
import { Switch } from '@/components/ui/switch';
import { useMCPs } from '@/hooks/useMCPs.ts';
import type { WorkspaceMcpStatus } from '@/hooks/useWorkspace';
import { useTranslation } from '@/i18n/useI18n.ts';

interface McpPanelProps {
	/** The MCP servers equipped in the workspace. */
	mcps: WorkspaceMcpStatus[];
	/** Whether the MCP list is still loading. */
	loading?: boolean;
	/** Whether existing MCP data is being refreshed. */
	refreshing?: boolean;
	error: Error | null;
	onRetry: () => Promise<void>;
	/**
	 * Add one or more MCP servers to the workspace.
	 *
	 * @param mcps - The MCP client configs to add.
	 */
	onAdd: (mcps: MCPClient[]) => Promise<void>;
	onAddFromLibrary: (mcpIds: string[]) => Promise<void>;
	/**
	 * Remove an MCP server by name.
	 *
	 * @param name - The MCP server name to remove.
	 */
	onRemove: (name: string) => Promise<void>;
	onSetEnabled: (name: string, enabled: boolean) => Promise<void>;
	/** Update one raw MCP tool without reconnecting its server. */
	onSetToolEnabled: (mcpName: string, toolName: string, enabled: boolean) => Promise<void>;
}

interface ToolSelection {
	openTool: string | null;
	onToolOpenChange: (rawName: string, open: boolean) => void;
}

interface McpRowProps extends ToolSelection {
	mcp: WorkspaceMcpStatus;
	refreshing: boolean;
	/**
	 * The same MCP in the user's library, matched by name. The workspace
	 * stores only what it needs to connect, so the icon, author and
	 * description come from there — and are absent for one that was never
	 * installed through the library.
	 */
	installed?: MCPView;
	onDelete: () => void;
	onToggle: (enabled: boolean) => Promise<void>;
	onToolToggle: (toolName: string, enabled: boolean) => void;
	isToolPending: (toolName: string) => boolean;
}

type ToolDetailSide = 'left' | 'right' | 'inline';

function McpToolRow({
	tool,
	side,
	open,
	setOpen,
}: {
	tool: ToolInfo;
	side: ToolDetailSide;
	open: boolean;
	setOpen: (open: boolean) => void;
}) {
	const triggerRef = useRef<HTMLButtonElement>(null);
	const contentRef = useRef<HTMLDivElement>(null);
	const summary = (
		<>
			<span className="truncate font-mono text-xs">{tool.name}</span>
			{tool.description && (
				<span className="line-clamp-2 text-xs text-muted-foreground">
					{tool.description}
				</span>
			)}
		</>
	);
	const details = (
		<>
			<p className="font-mono font-medium">{tool.name}</p>
			{tool.description && <p className="whitespace-pre-wrap">{tool.description}</p>}
			{tool.input_schema && <McpToolParameters schema={tool.input_schema} />}
		</>
	);
	const triggerClass =
		'flex min-w-0 flex-col gap-y-0.5 rounded-sm text-left focus-visible:outline-ring';

	function hover(open: boolean, event: React.PointerEvent<HTMLDivElement>) {
		const focused = event.currentTarget.ownerDocument.activeElement;
		const focusOwnsDetails =
			focused?.closest('[data-mcp-tool-details]') ||
			focused?.matches('[data-mcp-tool-trigger][aria-expanded="true"]:focus-visible');
		if (event.pointerType === 'mouse' && !focusOwnsDetails) {
			setOpen(open);
		}
	}

	if (side === 'inline') {
		return (
			<LazyDetails
				className="min-w-0"
				summaryClassName={`${triggerClass} cursor-pointer [&::-webkit-details-marker]:hidden`}
				summary={summary}
			>
				{() => (
					<div className="mt-1 max-h-[min(14rem,35dvh)] space-y-2 overflow-y-auto overscroll-contain rounded-md bg-muted p-3 text-xs wrap-anywhere">
						{details}
					</div>
				)}
			</LazyDetails>
		);
	}

	return (
		<div
			onPointerEnter={(event) => hover(true, event)}
			onPointerLeave={(event) => hover(false, event)}
		>
			<Popover open={open} onOpenChange={setOpen}>
				<PopoverTrigger
					ref={triggerRef}
					data-mcp-tool-trigger=""
					type="button"
					className={`${triggerClass} w-full`}
					onFocus={() => setOpen(true)}
					onClick={(event) => {
						event.preventDefault();
						setOpen(true);
						if (event.detail === 0) {
							requestAnimationFrame(() =>
								contentRef.current?.querySelector('summary')?.focus(),
							);
						}
					}}
				>
					{summary}
				</PopoverTrigger>
				<PopoverContent
					ref={contentRef}
					data-mcp-tool-details=""
					aria-label={tool.name}
					side={side}
					align="start"
					sideOffset={0}
					collisionPadding={8}
					onOpenAutoFocus={(event) => event.preventDefault()}
					onCloseAutoFocus={(event) => event.preventDefault()}
					onEscapeKeyDown={() => {
						if (contentRef.current?.contains(document.activeElement))
							triggerRef.current?.focus();
					}}
					className="block w-96 max-w-(--radix-popover-content-available-width) max-h-[min(24rem,var(--radix-popover-content-available-height))] space-y-2 overflow-y-auto overscroll-contain p-3 text-xs wrap-anywhere"
				>
					{details}
				</PopoverContent>
			</Popover>
		</div>
	);
}

function McpToolList({
	mcp,
	openTool,
	onToolOpenChange,
	onToolToggle,
	isToolPending,
}: Pick<McpRowProps, 'mcp' | 'onToolToggle' | 'isToolPending'> & ToolSelection) {
	const { t } = useTranslation();
	const listRef = useRef<HTMLDivElement>(null);
	const [side, setSide] = useState<ToolDetailSide>('inline');

	useLayoutEffect(() => {
		const list = listRef.current;
		if (!list) return;
		const measure = () => {
			const { left, right } = list.getBoundingClientRect();
			// Leave room for a readable schema, the arrow and the viewport gutter.
			const minSpace = 240 + 6 + 8;
			if (left >= minSpace) setSide('left');
			else if (document.documentElement.clientWidth - right >= minSpace) setSide('right');
			else setSide('inline');
		};
		measure();
		const observer = new ResizeObserver(measure);
		observer.observe(list);
		observer.observe(document.documentElement);
		return () => observer.disconnect();
	}, []);

	return (
		<div ref={listRef} className="flex min-w-0 flex-col gap-y-1">
			{mcp.tools.map((tool) => (
				<div
					key={tool.raw_name}
					className="flex min-w-0 items-start gap-3 rounded-md px-2 py-2 hover:bg-muted/50"
				>
					<div className={`min-w-0 flex-1 ${tool.enabled ? '' : 'opacity-60'}`}>
						<McpToolRow
							tool={tool}
							side={side}
							open={openTool === tool.raw_name}
							setOpen={(open) => onToolOpenChange(tool.raw_name, open)}
						/>
					</div>
					<Switch
						size="sm"
						checked={tool.enabled}
						disabled={
							!mcp.enabled ||
							isToolPending(tool.raw_name) ||
							mcp.tool_catalog_read_only
						}
						onCheckedChange={(enabled) => onToolToggle(tool.raw_name, enabled)}
						aria-label={t(
							tool.enabled ? 'panel.mcp.disableTool' : 'panel.mcp.enableTool',
							{
								name: tool.name,
							},
						)}
					/>
				</div>
			))}
		</div>
	);
}

/**
 * One MCP in the workspace: what it is on top, what it gives you below.
 *
 * The tool list is worth a click but not the space — it is collapsed
 * behind a count. A failed MCP has no tools to show, so it gets the
 * reason instead.
 */
function McpRow({
	mcp,
	installed,
	onDelete,
	openTool,
	onToolOpenChange,
	refreshing,
	onToggle,
	onToolToggle,
	isToolPending,
}: McpRowProps) {
	const { t } = useTranslation();
	const [open, setOpen] = useState(false);
	const [pendingServer, setPendingServer] = useState(false);
	const toggleServer = async (enabled: boolean) => {
		setPendingServer(true);
		try {
			await onToggle(enabled);
		} catch {
			// The API client displays the failed request.
		} finally {
			setPendingServer(false);
		}
	};
	const enabledCount = mcp.tools.filter((tool) => tool.enabled).length;
	const allowlistMode = mcp.enable_tools !== null && mcp.enable_tools !== undefined;

	return (
		<Item variant="outline" className="group/mcp">
			<ItemMedia>
				<Avatar className="rounded-md">
					<AvatarImage
						src={installed?.icon_url ?? undefined}
						alt={mcp.name}
						loading="lazy"
					/>
					<AvatarFallback className="rounded-md">
						{mcp.name.slice(0, 1).toUpperCase()}
					</AvatarFallback>
				</Avatar>
			</ItemMedia>

			<ItemContent>
				<ItemTitle>
					<div className="truncate font-medium">{mcp.name}</div>
					{allowlistMode && (
						<Badge
							variant="outline"
							className="shrink-0 font-normal text-muted-foreground"
							title={t('panel.mcp.allowlistModeDescription')}
						>
							{t('panel.mcp.allowlistMode')}
						</Badge>
					)}
					{installed?.author && (
						<span className="text-xs text-muted-foreground">@{installed.author}</span>
					)}
					<span className="text-xs text-muted-foreground/50">
						{mcp.mcp_config.type === 'stdio_mcp' ? '#stdio' : '#http'}
					</span>
				</ItemTitle>
				{installed?.description && (
					<ItemDescription className="line-clamp-1">
						{installed.description}
					</ItemDescription>
				)}
			</ItemContent>

			<ItemActions>
				{!mcp.enabled ? (
					<Badge variant="secondary">{t('panel.mcp.paused')}</Badge>
				) : mcp.is_healthy === null ? (
					<Badge variant="secondary" role="status">
						{t(refreshing ? 'panel.mcp.checking' : 'panel.mcp.healthUnknown')}
					</Badge>
				) : (
					<span
						className={`size-2 shrink-0 rounded-full ${mcp.is_healthy ? 'bg-green-500' : 'bg-red-500'}`}
						title={t(mcp.is_healthy ? 'panel.mcp.healthy' : 'panel.mcp.unhealthy')}
					/>
				)}
				<Switch
					size="sm"
					aria-label={t('panel.mcp.serverSwitch', { name: mcp.name })}
					checked={mcp.enabled}
					disabled={
						pendingServer || mcp.tools.some((tool) => isToolPending(tool.raw_name))
					}
					onCheckedChange={toggleServer}
				/>
				{/* Only on hover: deleting is rare, and a delete button on
				    every row competes with the status for attention. */}
				<Button
					variant="secondary"
					size="icon-sm"
					onClick={onDelete}
					title={t('common.delete')}
				>
					<Trash className="size-3" />
				</Button>
			</ItemActions>

			<ItemFooter className="min-w-0 empty:hidden">
				{!mcp.enabled && !mcp.tool_catalog_available ? (
					<p className="text-xs text-muted-foreground">{t('panel.mcp.noCatalogYet')}</p>
				) : !mcp.enabled || mcp.is_healthy ? (
					<Collapsible open={open} onOpenChange={setOpen} className="min-w-0 basis-full">
						<CollapsibleTrigger asChild>
							<Button
								variant={'secondary'}
								className="w-full justify-between text-muted-foreground"
								size="sm"
							>
								{mcp.enabled
									? t('panel.mcp.toolsCount', {
											enabled: enabledCount,
											total: mcp.tools.length,
										})
									: t('common.disabled')}
								<ChevronRight
									className={`shrink-0 transition-transform ${open ? 'rotate-90' : ''}`}
								/>
							</Button>
						</CollapsibleTrigger>
						<CollapsibleContent className="flex w-full flex-col gap-y-1 px-3 py-2">
							{!mcp.enabled ? (
								<p className="text-xs text-muted-foreground">
									{t('panel.mcp.pausedTools')}
								</p>
							) : (
								mcp.tool_catalog_read_only && (
									<p className="text-xs text-muted-foreground">
										{t('panel.mcp.readOnlyCatalog')}
									</p>
								)
							)}
							{mcp.enabled && mcp.tools.length > 0 && enabledCount === 0 && (
								<div className="flex items-start gap-2 rounded-md border border-border/70 bg-muted/40 px-2.5 py-2 text-xs text-muted-foreground">
									<CircleOff className="mt-0.5 size-3.5 shrink-0" />
									<span>{t('panel.mcp.allToolsDisabled')}</span>
								</div>
							)}
							<McpToolList
								mcp={mcp}
								onToolToggle={onToolToggle}
								isToolPending={(rawName) => pendingServer || isToolPending(rawName)}
								openTool={openTool}
								onToolOpenChange={onToolOpenChange}
							/>
						</CollapsibleContent>
					</Collapsible>
				) : mcp.is_healthy === false ? (
					<Alert
						variant="destructive"
						className="basis-full border-red-200 bg-red-50 text-destructive dark:border-red-900 dark:bg-red-950 dark:text-red-50"
					>
						<TriangleAlert />
						<AlertTitle>{t('panel.mcp.unhealthy')}</AlertTitle>
						{mcp.error && (
							<AlertDescription className="break-words">{mcp.error}</AlertDescription>
						)}
					</Alert>
				) : null}
			</ItemFooter>
		</Item>
	);
}

/**
 * Pure content body for the MCP dock panel: a search box, the list of
 * equipped MCP servers, and an "Add MCP" action. Holds only local UI
 * state (search text, delete confirmation target); all data arrives
 * via props so it owns no data fetching.
 *
 * Renders without its own header/border — the surrounding `Panel`
 * chrome (from `PanelDock`) provides those.
 *
 * @param mcps - The MCP servers to list.
 * @param loading - Whether the list is loading.
 * @param onAdd - Add-MCP callback for a hand-written config.
 * @param onAddFromLibrary - Add-MCP callback for library picks.
 * @param onRemove - Remove-MCP callback.
 * @returns The MCP panel body.
 */
export function McpPanel({
	mcps,
	loading = false,
	refreshing = false,
	error,
	onRetry,
	onAdd,
	onAddFromLibrary,
	onRemove,
	onSetEnabled,
	onSetToolEnabled,
}: McpPanelProps) {
	const { t } = useTranslation();
	const [search, setSearch] = useState('');
	const [deleteOpen, setDeleteOpen] = useState(false);
	const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
	const [pendingTools, setPendingTools] = useState<Set<string>>(new Set());
	const [openTool, setOpenTool] = useState<{ mcpName: string; rawName: string } | null>(null);
	// The workspace stores only what it takes to connect, so the display
	// fields are looked up in the library, matched on the shared name.
	const { mcps: library } = useMCPs();
	const byName = new Map(library.map((mcp) => [mcp.name, mcp]));

	const filtered = search
		? mcps.filter((m) => m.name.toLowerCase().includes(search.toLowerCase()))
		: mcps;

	const toggleTool = async (mcpName: string, toolName: string, enabled: boolean) => {
		const key = `${mcpName}:${toolName}`;
		setPendingTools((current) => new Set(current).add(key));
		try {
			await onSetToolEnabled(mcpName, toolName, enabled);
		} catch {
			// The API client reports the error and the hook restores this tool.
		} finally {
			setPendingTools((current) => {
				const next = new Set(current);
				next.delete(key);
				return next;
			});
		}
	};

	return (
		<div className="flex flex-col flex-1 min-h-0 gap-y-2">
			<div className="flex items-center justify-between gap-2">
				<span className="text-muted-foreground text-sm">{t('panel.mcp.description')}</span>
				{refreshing && (
					<span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
						<RefreshCw className="size-3" />
						{t('panel.mcp.refreshing')}
					</span>
				)}
			</div>
			<InputGroup>
				<InputGroupInput
					placeholder={t('panel.mcp.searchPlaceholder')}
					value={search}
					onChange={(e) => setSearch(e.target.value)}
				/>
				<InputGroupAddon align="inline-end">
					<Search />
				</InputGroupAddon>
			</InputGroup>

			{error && (
				<Alert>
					<TriangleAlert />
					<AlertTitle>{t('panel.mcp.loadFailed')}</AlertTitle>
					<AlertDescription className="flex flex-col items-start gap-2">
						<span className="break-words">{error.message}</span>
						<Button variant="outline" size="sm" onClick={onRetry}>
							<RefreshCw />
							{t('error.retry')}
						</Button>
					</AlertDescription>
				</Alert>
			)}
			{(loading || refreshing) && mcps.length === 0 ? (
				<div className="flex flex-col gap-2" aria-label={t('panel.loading')}>
					{[0, 1, 2].map((item) => (
						<div key={item} className="rounded-lg border p-3">
							<div className="flex items-center gap-3">
								<Skeleton className="size-9 rounded-md" />
								<div className="flex min-w-0 flex-1 flex-col gap-2">
									<Skeleton className="h-3.5 w-2/5" />
									<Skeleton className="h-3 w-3/4" />
								</div>
							</div>
						</div>
					))}
				</div>
			) : filtered.length === 0 && !error ? (
				<PanelEmpty
					icon={search ? SearchX : Unplug}
					title={search ? t('panel.search.emptyTitle') : t('panel.mcp.emptyTitle')}
					description={
						search
							? t('panel.search.emptyDescription', { query: search })
							: t('panel.mcp.emptyDescription')
					}
				/>
			) : (
				<div className="flex flex-col flex-1 min-h-0 gap-y-2 overflow-y-auto scroll-fade-y">
					{filtered.map((mcp) => (
						<McpRow
							key={mcp.name}
							mcp={mcp}
							openTool={openTool?.mcpName === mcp.name ? openTool.rawName : null}
							onToolOpenChange={(rawName, open) => {
								if (open) setOpenTool({ mcpName: mcp.name, rawName });
								else
									setOpenTool((current) =>
										current?.mcpName === mcp.name && current.rawName === rawName
											? null
											: current,
									);
							}}
							refreshing={refreshing}
							installed={byName.get(mcp.name)}
							onToggle={(enabled) => onSetEnabled(mcp.name, enabled)}
							onDelete={() => {
								setDeleteTarget(mcp.name);
								setDeleteOpen(true);
							}}
							onToolToggle={(toolName, enabled) => {
								void toggleTool(mcp.name, toolName, enabled);
							}}
							isToolPending={(toolName) =>
								pendingTools.has(`${mcp.name}:${toolName}`)
							}
						/>
					))}
				</div>
			)}

			<AddMCPDialog
				present={new Set(mcps.map((m) => m.name))}
				onAdd={onAdd}
				onAddFromLibrary={onAddFromLibrary}
			>
				<Button variant="default">
					<PlusCircle />
					{t('panel.mcp.add')}
				</Button>
			</AddMCPDialog>

			<DeleteDialog
				open={deleteOpen}
				onOpenChange={setDeleteOpen}
				title={t('common.deleteTitle', {
					entity: t('dialog-mcp-delete.entity'),
					name: deleteTarget ?? '',
				})}
				description={t('common.deleteDescription')}
				onConfirm={async () => {
					if (deleteTarget) await onRemove(deleteTarget);
				}}
			/>
		</div>
	);
}
