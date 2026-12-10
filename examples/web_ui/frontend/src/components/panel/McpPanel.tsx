import {
	ChevronRight,
	PlusCircle,
	Search,
	SearchX,
	Trash,
	TriangleAlert,
	Unplug,
} from 'lucide-react';
import { useLayoutEffect, useRef, useState } from 'react';

import type { MCPClient, MCPClientStatus, MCPView, ToolInfo } from '@/api';
import { AddMCPDialog } from '@/components/dialog/AddMCPDialog.tsx';
import { DeleteDialog } from '@/components/dialog/DeleteDialog.tsx';
import { McpToolParameters } from '@/components/panel/McpToolParameters';
import { PanelEmpty } from '@/components/panel/PanelEmpty';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert.tsx';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar.tsx';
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
import { useMCPs } from '@/hooks/useMCPs.ts';
import { useTranslation } from '@/i18n/useI18n.ts';

interface McpPanelProps {
	/** The MCP servers equipped in the workspace. */
	mcps: MCPClientStatus[];
	/** Whether the MCP list is still loading. */
	loading?: boolean;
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
}

interface ToolSelection {
	openTool: ToolInfo | null;
	onToolOpenChange: (tool: ToolInfo, open: boolean) => void;
}

interface McpRowProps extends ToolSelection {
	mcp: MCPClientStatus;
	/**
	 * The same MCP in the user's library, matched by name. The workspace
	 * stores only what it needs to connect, so the icon, author and
	 * description come from there — and are absent for one that was never
	 * installed through the library.
	 */
	installed?: MCPView;
	onDelete: () => void;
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

function McpToolList({ tools, openTool, onToolOpenChange }: { tools: ToolInfo[] } & ToolSelection) {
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
			{tools.map((tool) => (
				<McpToolRow
					key={tool.name}
					tool={tool}
					side={side}
					open={openTool === tool}
					setOpen={(open) => onToolOpenChange(tool, open)}
				/>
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
function McpRow({ mcp, installed, onDelete, openTool, onToolOpenChange }: McpRowProps) {
	const { t } = useTranslation();
	const [open, setOpen] = useState(false);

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
				<span
					className={`size-2 shrink-0 rounded-full ${mcp.is_healthy ? 'bg-green-500' : 'bg-red-500'}`}
					title={t(mcp.is_healthy ? 'panel.mcp.healthy' : 'panel.mcp.unhealthy')}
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

			<ItemFooter className="min-w-0">
				{mcp.is_healthy ? (
					<Collapsible open={open} onOpenChange={setOpen} className="min-w-0 basis-full">
						<CollapsibleTrigger asChild>
							<Button
								variant={'secondary'}
								className="w-full justify-between text-muted-foreground"
								size="sm"
							>
								{t('panel.mcp.tools', { count: mcp.tools.length })}
								<ChevronRight
									className={`shrink-0 transition-transform ${open ? 'rotate-90' : ''}`}
								/>
							</Button>
						</CollapsibleTrigger>
						<CollapsibleContent className="w-full px-3 py-2">
							<McpToolList
								tools={mcp.tools}
								openTool={openTool}
								onToolOpenChange={onToolOpenChange}
							/>
						</CollapsibleContent>
					</Collapsible>
				) : (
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
				)}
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
	onAdd,
	onAddFromLibrary,
	onRemove,
}: McpPanelProps) {
	const { t } = useTranslation();
	const [search, setSearch] = useState('');
	const [deleteOpen, setDeleteOpen] = useState(false);
	const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
	const [openTool, setOpenTool] = useState<ToolInfo | null>(null);

	function onToolOpenChange(tool: ToolInfo, open: boolean) {
		if (open) setOpenTool(tool);
		else setOpenTool((current) => (current === tool ? null : current));
	}
	// The workspace stores only what it takes to connect, so the display
	// fields are looked up in the library, matched on the shared name.
	const { mcps: library } = useMCPs();
	const byName = new Map(library.map((mcp) => [mcp.name, mcp]));

	const filtered = search
		? mcps.filter((m) => m.name.toLowerCase().includes(search.toLowerCase()))
		: mcps;

	return (
		<div className="flex flex-col flex-1 min-h-0 gap-y-2">
			<span className="text-muted-foreground text-sm">{t('panel.mcp.description')}</span>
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

			{loading ? (
				<div className="flex flex-1 items-center justify-center">
					<p className="text-muted-foreground text-sm">{t('panel.loading')}</p>
				</div>
			) : filtered.length === 0 ? (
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
							openTool={openTool}
							onToolOpenChange={onToolOpenChange}
							installed={byName.get(mcp.name)}
							onDelete={() => {
								setDeleteTarget(mcp.name);
								setDeleteOpen(true);
							}}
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
