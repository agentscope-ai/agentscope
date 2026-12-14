import { useState, useEffect, useCallback, useLayoutEffect, useMemo, useRef } from 'react';

import { workspaceApi } from '@/api';
import type { MCPClient, MCPClientStatus, Skill } from '@/api';
import { ApiError } from '@/api/client';
import type { UploadOptions } from '@/api/workspace';

function pausedMcp(row: MCPClientStatus): MCPClientStatus {
	return {
		...row,
		enabled: false,
		is_healthy: false,
		error: null,
		tool_catalog_read_only: true,
		tools: row.tools.map(({ name, raw_name, description, enabled }) => ({
			name,
			raw_name,
			description,
			enabled,
		})),
	};
}

export function useWorkspace(
	agentId: string | null,
	sessionId: string | null,
	mcpVisible: boolean,
) {
	const [mcps, setMcps] = useState<MCPClientStatus[]>([]);
	const [skills, setSkills] = useState<Skill[]>([]);
	const [loading, setLoading] = useState(false);
	const [refreshing, setRefreshing] = useState(false);
	const [skillsLoading, setSkillsLoading] = useState(false);
	const [mcpError, setMcpError] = useState<Error | null>(null);
	const [skillsError, setSkillsError] = useState<Error | null>(null);

	const session = useMemo(() => ({ agentId, sessionId }), [agentId, sessionId]);
	const activeSession = useRef<typeof session | null>(null);
	const mcpRequestGeneration = useRef(0);
	const hasMcpDeclarations = useRef(false);
	const pausedDuringFetch = useRef(new Set<string>());

	const fetchMcps = useCallback(async (visit: typeof session, initial: boolean) => {
		if (activeSession.current !== visit || !visit.agentId || !visit.sessionId) return;
		const generation = ++mcpRequestGeneration.current;
		const paused = new Set<string>();
		pausedDuringFetch.current = paused;
		const isCurrent = () =>
			activeSession.current === visit && generation === mcpRequestGeneration.current;
		const applyRows = (rows: MCPClientStatus[]) => {
			if (paused.size === 0) {
				setMcps(rows);
				return;
			}
			setMcps((current) => {
				const preserved = new Map(
					current.filter((mcp) => !mcp.enabled).map((mcp) => [mcp.name, mcp]),
				);
				return rows.map((row) =>
					paused.has(row.name) ? (preserved.get(row.name) ?? pausedMcp(row)) : row,
				);
			});
		};
		if (!initial) setRefreshing(true);
		setMcpError(null);
		try {
			if (!hasMcpDeclarations.current) {
				const specs = await workspaceApi.mcp.listForManagement(
					visit.agentId,
					visit.sessionId,
					true,
				);
				if (!isCurrent()) return;
				hasMcpDeclarations.current = true;
				applyRows(specs);
				setLoading(false);
				if (specs.length === 0) return;
				setRefreshing(true);
			}
			const result = await workspaceApi.mcp.listForManagement(visit.agentId, visit.sessionId);
			if (isCurrent()) applyRows(result);
		} catch (e) {
			if (isCurrent()) setMcpError(e as Error);
		} finally {
			if (isCurrent()) {
				setLoading(false);
				setRefreshing(false);
			}
		}
	}, []);

	const refetch = useCallback(async () => {
		const visit = activeSession.current;
		if (visit && visit.agentId === agentId && visit.sessionId === sessionId) {
			await fetchMcps(visit, false);
		}
	}, [agentId, sessionId, fetchMcps]);

	const refetchSkills = useCallback(async () => {
		if (!agentId || !sessionId) {
			setSkills([]);
			return;
		}
		setSkillsError(null);
		setSkillsLoading(true);
		try {
			setSkills(await workspaceApi.skill.list(agentId, sessionId));
		} catch (e) {
			setSkillsError(e as Error);
		} finally {
			setSkillsLoading(false);
		}
	}, [agentId, sessionId]);

	useLayoutEffect(() => {
		activeSession.current = mcpVisible ? session : null;
		hasMcpDeclarations.current = false;
		setMcps([]);
		setMcpError(null);
		setRefreshing(false);
		setLoading(Boolean(mcpVisible && session.agentId && session.sessionId));
		if (mcpVisible) void fetchMcps(session, true);
		return () => {
			activeSession.current = null;
		};
	}, [session, mcpVisible, fetchMcps]);
	useEffect(() => {
		refetchSkills();
	}, [refetchSkills]);

	const addMcps = useCallback(
		async (clients: MCPClient[]) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			const existingNames = new Set(mcps.map((m) => m.name));
			for (const mcp of clients) {
				if (existingNames.has(mcp.name)) {
					throw new Error(`MCP server "${mcp.name}" already exists in this workspace.`);
				}
			}
			const batchNames = new Set<string>();
			for (const mcp of clients) {
				if (batchNames.has(mcp.name)) {
					throw new Error(`Duplicate MCP server name "${mcp.name}" in configuration.`);
				}
				batchNames.add(mcp.name);
			}
			for (const mcp of clients) {
				await workspaceApi.mcp.add(agentId, sessionId, mcp);
			}
			await refetch();
		},
		[agentId, sessionId, mcps, refetch],
	);

	const addMcpsFromLibrary = useCallback(
		async (mcpIds: string[]) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			const result = await workspaceApi.mcp.addFromLibrary(agentId, sessionId, mcpIds);
			await refetch();
			// Reported per MCP, so a partial success is still a success for
			// what landed; surface only what did not.
			const failures = Object.entries(result.failed);
			if (failures.length > 0) {
				throw new Error(failures.map(([name, why]) => `${name}: ${why}`).join('\n'));
			}
		},
		[agentId, sessionId, refetch],
	);

	const removeMcp = useCallback(
		async (mcpName: string) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			await workspaceApi.mcp.remove(mcpName, agentId, sessionId);
			await refetch();
		},
		[agentId, sessionId, refetch],
	);

	const setMcpEnabled = useCallback(
		async (mcpName: string, enabled: boolean) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			await workspaceApi.mcp.setEnabled(agentId, sessionId, mcpName, enabled);
			if (activeSession.current !== session) return;
			const knownCatalog = mcps.find(
				(mcp) => mcp.name === mcpName && mcp.tool_catalog_available,
			);
			setMcps((current) =>
				current.map((mcp) => {
					if (mcp.name !== mcpName) return mcp;
					if (enabled) return { ...mcp, enabled, is_healthy: null, error: null };
					return pausedMcp(mcp.tool_catalog_available ? mcp : (knownCatalog ?? mcp));
				}),
			);
			if (enabled) {
				void refetch();
				return;
			}
			// An older health check can still finish for the other rows.
			const paused = pausedDuringFetch.current;
			paused.add(mcpName);
			if (knownCatalog) return;
			// The backend may have a cached catalog even if discovery failed in the panel.
			const isCurrent = () =>
				activeSession.current === session && pausedDuringFetch.current === paused;
			void workspaceApi.mcp
				.listForManagement(agentId, sessionId, true)
				.then((rows) => {
					const row = rows.find((mcp) => mcp.name === mcpName);
					if (isCurrent() && row && !row.enabled) {
						setMcps((current) =>
							current.map((mcp) => (mcp.name === mcpName ? row : mcp)),
						);
					}
				})
				.catch((e) => {
					if (isCurrent()) setMcpError(e as Error);
				});
		},
		[agentId, sessionId, mcps, refetch, session],
	);

	const setMcpToolEnabled = useCallback(
		async (mcpName: string, toolName: string, enabled: boolean) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			const previous = mcps
				.find((mcp) => mcp.name === mcpName)
				?.tools.find((tool) => tool.raw_name === toolName)?.enabled;
			const updateTool = (value: boolean) => {
				if (activeSession.current !== session) return;
				setMcps((current) =>
					current.map((mcp) =>
						mcp.name !== mcpName
							? mcp
							: {
									...mcp,
									tools: mcp.tools.map((tool) =>
										tool.raw_name === toolName
											? { ...tool, enabled: value }
											: tool,
									),
								},
					),
				);
			};
			updateTool(enabled);

			try {
				await workspaceApi.mcp.setToolEnabled(
					agentId,
					sessionId,
					mcpName,
					toolName,
					enabled,
				);
			} catch (e) {
				if (previous !== undefined) updateTool(previous);
				if (e instanceof ApiError && [404, 409, 503].includes(e.status)) {
					await refetch();
				}
				throw e;
			}
			updateTool(enabled);
			await refetch();
		},
		[agentId, sessionId, mcps, refetch, session],
	);

	const uploadSkill = useCallback(
		async (files: File[], options: UploadOptions = {}) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			await workspaceApi.skill.upload(agentId, sessionId, files, options);
			await refetchSkills();
		},
		[agentId, sessionId, refetchSkills],
	);

	const addSkillsFromLibrary = useCallback(
		async (skillIds: string[]) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			const result = await workspaceApi.skill.addFromLibrary(agentId, sessionId, skillIds);
			await refetchSkills();
			// Reported per skill, so a partial success is still a success
			// for what landed; surface only what did not.
			const failures = Object.entries(result.failed);
			if (failures.length > 0) {
				throw new Error(failures.map(([name, why]) => `${name}: ${why}`).join('\n'));
			}
		},
		[agentId, sessionId, refetchSkills],
	);

	const removeSkill = useCallback(
		async (skillName: string) => {
			if (!agentId || !sessionId) throw new Error('No agent/session selected');
			await workspaceApi.skill.remove(skillName, agentId, sessionId);
			await refetchSkills();
		},
		[agentId, sessionId, refetchSkills],
	);

	return {
		mcps,
		loading,
		refreshing,
		mcpError,
		error: mcpError ?? skillsError,
		refetch,
		addMcps,
		addMcpsFromLibrary,
		removeMcp,
		setMcpEnabled,
		setMcpToolEnabled,
		skills,
		skillsLoading,
		uploadSkill,
		addSkillsFromLibrary,
		removeSkill,
	};
}
