# -*- coding: utf-8 -*-
"""Test cases for Toolkit skill-related functionality."""
import json
import os
import tempfile
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import AnyString

from agentscope.exception import (
    ToolGroupInactiveError,
    ToolNotFoundError,
)
from agentscope.message import ToolCallBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.skill import SkillLoaderBase, Skill
from agentscope.state import AgentState
from agentscope.tool import (
    ToolBase,
    ToolChunk,
    ToolGroup,
    Toolkit,
    ToolResponse,
)


def _make_skill(
    name: str,
    description: str = "desc",
    dir_: str = "/tmp",
) -> Skill:
    """Helper function to create a Skill object for testing."""
    return Skill(
        name=name,
        description=description,
        dir=dir_,
        markdown="",
        updated_at=0.0,
    )


class MockSkillLoader(SkillLoaderBase):
    """A mock skill loader for testing."""

    def __init__(self, skills: list[Skill]) -> None:
        self._skills = skills

    async def list_skills(self) -> list[Skill]:
        """Return a list of all skills."""
        return self._skills


class ToolkitSkillTest(IsolatedAsyncioTestCase):
    """Test cases for Toolkit skill functionality."""

    async def test_init_with_various_types(self) -> None:
        """Test Toolkit initialization with str path, SkillLoaderBase, and
        direct Skill objects, then assert get_skill_instructions output."""
        with tempfile.TemporaryDirectory() as skill_dir:
            # Create a minimal SKILL.md so LocalSkillLoader can load it
            skill_md_path = os.path.join(skill_dir, "SKILL.md")
            with open(skill_md_path, "w", encoding="utf-8") as f:
                f.write(
                    "---\n"
                    "name: path_skill\n"
                    "description: A skill loaded from a path\n"
                    "---\n\n"
                    "# Path Skill\n",
                )

            loader_skill = _make_skill(
                "loader_skill",
                description="A skill from loader",
                dir_="/loader/dir",
            )
            direct_skill = _make_skill(
                "direct_skill",
                description="A directly provided skill",
                dir_="/direct/dir",
            )

            toolkit = Toolkit(
                skills_or_loaders=[
                    skill_dir,  # str -> LocalSkillLoader
                    MockSkillLoader([loader_skill]),  # SkillLoaderBase
                    direct_skill,  # Skill directly
                ],
            )

            result = await toolkit.get_skill_instructions()

            self.assertEqual(
                result,
                # pylint: disable=line-too-long
                f"""<agent-skills>
Skills are a collection of instructions, scripts, and resources to extend your capabilities.

**IMPORTANT**: Skills are NOT tools, and you cannot call a skill directly. To use a skill, you MUST use the `Skill` tool to read the skill's full instructions, and then follow those instructions to use the tools and resources provided by the skill.

# Available Skills:
<skill>
<name>path_skill</name>
<description>A skill loaded from a path</description>
<dir>{skill_dir}</dir>
</skill>
<skill>
<name>loader_skill</name>
<description>A skill from loader</description>
<dir>/loader/dir</dir>
</skill>
<skill>
<name>direct_skill</name>
<description>A directly provided skill</description>
<dir>/direct/dir</dir>
</skill>
</agent-skills>""",  # noqa: E501
            )

    async def test_get_skill_instructions_no_skills(self) -> None:
        """Test that get_skill_instructions returns None when no skills
        registered."""
        toolkit = Toolkit()
        result = await toolkit.get_skill_instructions()
        self.assertIsNone(result)

    async def test_get_skill_instructions_multiple_loaders(self) -> None:
        """Test that get_skill_instructions aggregates skills from multiple
        loaders."""
        loader1 = MockSkillLoader([_make_skill("skill_x")])
        loader2 = MockSkillLoader([_make_skill("skill_y")])
        toolkit = Toolkit(skills_or_loaders=[loader1, loader2])

        result = await toolkit.get_skill_instructions()

        self.assertEqual(
            result,
            # pylint: disable=line-too-long
            """<agent-skills>
Skills are a collection of instructions, scripts, and resources to extend your capabilities.

**IMPORTANT**: Skills are NOT tools, and you cannot call a skill directly. To use a skill, you MUST use the `Skill` tool to read the skill's full instructions, and then follow those instructions to use the tools and resources provided by the skill.

# Available Skills:
<skill>
<name>skill_x</name>
<description>desc</description>
<dir>/tmp</dir>
</skill>
<skill>
<name>skill_y</name>
<description>desc</description>
<dir>/tmp</dir>
</skill>
</agent-skills>""",  # noqa: E501
        )

    async def test_get_skill_instructions_empty_loader(self) -> None:
        """Test that an empty loader contributes no skills."""
        loader = MockSkillLoader([])
        toolkit = Toolkit(skills_or_loaders=[loader])

        result = await toolkit.get_skill_instructions()
        self.assertIsNone(result)

    async def test_get_skill_instructions_includes_tool_group_skills(
        self,
    ) -> None:
        """Test that skill instructions include skills from custom groups."""
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    name="repair",
                    description="Repair tools",
                    skills_or_loaders=[
                        MockSkillLoader([_make_skill("repair_skill")]),
                    ],
                ),
            ],
        )

        result = await toolkit.get_skill_instructions()

        self.assertIsNotNone(result)
        assert result is not None
        self.assertIn("<name>repair_skill</name>", result)

    async def test_get_skill_instructions_filters_inactive_group_skills(
        self,
    ) -> None:
        """Test that inactive group skills are hidden from the prompt."""
        toolkit = Toolkit(
            skills_or_loaders=[MockSkillLoader([_make_skill("basic_skill")])],
            tool_groups=[
                ToolGroup(
                    name="repair",
                    description="Repair tools",
                    skills_or_loaders=[
                        MockSkillLoader([_make_skill("repair_skill")]),
                    ],
                ),
            ],
        )

        inactive_result = await toolkit.get_skill_instructions(
            activated_groups=[],
        )
        active_result = await toolkit.get_skill_instructions(
            activated_groups=["repair"],
        )

        self.assertIsNotNone(inactive_result)
        self.assertIsNotNone(active_result)
        assert inactive_result is not None
        assert active_result is not None
        self.assertIn("<name>basic_skill</name>", inactive_result)
        self.assertNotIn("<name>repair_skill</name>", inactive_result)
        self.assertIn("<name>basic_skill</name>", active_result)
        self.assertIn("<name>repair_skill</name>", active_result)


class ToolkitSkillViewerTest(IsolatedAsyncioTestCase):
    """Test cases for Toolkit SkillViewer functionality."""

    async def test_register_skill_and_get_function_schemas(self) -> None:
        """Test that registering skills makes SkillViewer available in
        function schemas."""
        skill = _make_skill("test_skill", description="A test skill")
        loader = MockSkillLoader([skill])
        toolkit = Toolkit(skills_or_loaders=[loader])

        schemas = await toolkit.get_tool_schemas()

        self.assertListEqual(
            schemas,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "Skill",
                        "description": (
                            "Retrieve a skill within the conversation. "
                            "When users asks you to perform tasks, check if "
                            "any of the available skills match. "
                            "Skills provide specialized capabilities and "
                            "domain knowledge."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "skill": {
                                    "type": "string",
                                    "description": "The exact name of the "
                                    "skill to view. ",
                                },
                            },
                            "required": ["skill"],
                        },
                    },
                },
            ],
        )

    async def test_call_skill_viewer_success(self) -> None:
        """Test calling SkillViewer with an existing skill."""
        skill = _make_skill(
            "my_skill",
            description="My test skill",
            dir_="/test/dir",
        )
        skill.markdown = "# My Skill\nThis is the skill content."
        loader = MockSkillLoader([skill])
        toolkit = Toolkit(skills_or_loaders=[loader])

        tool_call = ToolCallBlock(
            id="test_call_1",
            name="Skill",
            input=json.dumps({"skill": "my_skill"}),
        )
        state = AgentState()

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        self.assertEqual(len(chunks), 1)
        self.assertDictEqual(
            chunks[0].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "# My Skill\nThis is the skill content.",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        self.assertIsNotNone(response)
        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "# My Skill\nThis is the skill content.",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_call_1",
            },
        )

    async def test_call_skill_viewer_not_found(self) -> None:
        """Test calling SkillViewer with a non-existent skill."""
        skill = _make_skill("existing_skill")
        loader = MockSkillLoader([skill])
        toolkit = Toolkit(skills_or_loaders=[loader])

        tool_call = ToolCallBlock(
            id="test_call_2",
            name="Skill",
            input=json.dumps({"skill": "non_existent_skill"}),
        )
        state = AgentState()

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        self.assertEqual(len(chunks), 1)
        self.assertDictEqual(
            chunks[0].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "SkillNotFoundError: "
                        "Skill 'non_existent_skill' not found.",
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        self.assertIsNotNone(response)
        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "SkillNotFoundError: "
                        "Skill 'non_existent_skill' not found.",
                    },
                ],
                "state": "error",
                "metadata": {},
                "id": "test_call_2",
            },
        )

    async def test_skill_viewer_uses_active_tool_group_skills(self) -> None:
        """Test that activated custom-group skills expose SkillViewer."""
        skill = _make_skill("repair_skill")
        skill.markdown = "# Repair Skill\nUse this for repair tasks."
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    name="repair",
                    description="Repair tools",
                    skills_or_loaders=[MockSkillLoader([skill])],
                ),
            ],
        )

        schema_names = [
            schema["function"]["name"]
            for schema in await toolkit.get_tool_schemas(groups=["repair"])
        ]
        self.assertIn("Skill", schema_names)

        tool_call = ToolCallBlock(
            id="test_call_group_skill",
            name="Skill",
            input=json.dumps({"skill": "repair_skill"}),
        )
        state = AgentState()
        state.tool_context.activated_groups.append("repair")

        chunks = []
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(
            chunks[0].content[0].text,
            "# Repair Skill\nUse this for repair tasks.",
        )

    async def _assert_tool_call(
        self,
        toolkit: Toolkit,
        state: AgentState,
        call: ToolCallBlock,
        *,
        text: str,
        chunk_state: ToolResultState,
        response_state: ToolResultState,
    ) -> None:
        """Check the full text chunk and final response in stream order."""
        results = [item async for item in toolkit.call_tool(call, state)]
        content = [
            {
                "type": "text",
                "created_at": AnyString(),
                "finished_at": None,
                "id": AnyString(),
                "text": text,
            },
        ]
        self.assertEqual(
            [type(item) for item in results],
            [ToolChunk, ToolResponse],
        )
        self.assertEqual(
            [item.model_dump() for item in results],
            [
                {
                    "content": content,
                    "state": chunk_state,
                    "is_last": True,
                    "metadata": {},
                    "id": AnyString(),
                },
                {
                    "content": content,
                    "state": response_state,
                    "metadata": {},
                    "id": call.id,
                },
            ],
        )

    async def _assert_inactive_skill(
        self,
        toolkit: Toolkit,
        expected_error: str,
    ) -> AgentState:
        """Check that both entry points give the same activation hint."""
        state = AgentState()
        with self.assertRaises(ToolGroupInactiveError) as ctx:
            await toolkit.check_tool_available(
                "Skill",
                state.tool_context.activated_groups,
            )
        self.assertEqual(ctx.exception.message, expected_error)
        await self._assert_tool_call(
            toolkit,
            state,
            ToolCallBlock(
                id="inactive",
                name="Skill",
                input=json.dumps({"skill": "repair_skill"}),
            ),
            text=expected_error,
            chunk_state=ToolResultState.ERROR,
            response_state=ToolResultState.ERROR,
        )
        self.assertEqual(state.tool_context.activated_groups, [])
        return state

    async def _assert_repair_activation(
        self,
        toolkit: Toolkit,
        state: AgentState,
        skill: Skill,
    ) -> None:
        """Activate the group providing the requested skill and retry."""
        await self._assert_tool_call(
            toolkit,
            state,
            ToolCallBlock(
                id="reset",
                name="reset_tools",
                input=json.dumps({"repair": True}),
            ),
            text="The currently activated tool group(s): repair.",
            chunk_state=ToolResultState.SUCCESS,
            response_state=ToolResultState.SUCCESS,
        )
        self.assertEqual(state.tool_context.activated_groups, ["repair"])
        await self._assert_tool_call(
            toolkit,
            state,
            ToolCallBlock(
                id="active",
                name="Skill",
                input=json.dumps({"skill": skill.name}),
            ),
            text=skill.markdown,
            chunk_state=ToolResultState.RUNNING,
            response_state=ToolResultState.SUCCESS,
        )

    async def test_skill_name_as_tool_reports_skill_hint(self) -> None:
        """Calling a skill by name points the model at the Skill viewer."""
        skill = _make_skill("cron")
        toolkit = Toolkit(skills_or_loaders=[skill])

        with self.assertRaises(ToolNotFoundError) as ctx:
            await toolkit.check_tool_available("cron", [])

        self.assertEqual(
            ctx.exception.message,
            "ToolNotFoundError: The tool named 'cron' doesn't exist. "
            "'cron' is an agent skill, not a tool: call the 'Skill' tool "
            "with skill='cron' to read its instructions, then follow them.",
        )

    async def test_inactive_skill_hint_reuses_loader_result(self) -> None:
        """Each lookup must read the inactive loader only once."""
        skill = _make_skill("repair_skill")
        loader = MockSkillLoader([skill])
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup("repair", "Repair", skills_or_loaders=[loader]),
            ],
        )
        error = (
            "ToolGroupInactiveError: The tool 'Skill' in group 'repair' "
            "is currently inactive. You should first activate the group "
            "by calling the 'reset_tools' tool."
        )
        with patch.object(
            loader,
            "list_skills",
            side_effect=[[skill], RuntimeError("Unexpected refresh")],
        ) as listing:
            with self.assertRaises(ToolGroupInactiveError) as ctx:
                await toolkit.check_tool_available("Skill", [])
            self.assertEqual(ctx.exception.message, error)
            listing.assert_awaited_once_with()

            listing.reset_mock()
            listing.side_effect = [[skill], RuntimeError("Unexpected refresh")]
            await self._assert_tool_call(
                toolkit,
                AgentState(),
                ToolCallBlock(
                    id="inactive",
                    name="Skill",
                    input=json.dumps({"skill": skill.name}),
                ),
                text=error,
                chunk_state=ToolResultState.ERROR,
                response_state=ToolResultState.ERROR,
            )
            listing.assert_awaited_once_with()

    async def test_skill_appearing_in_active_group_on_lookup(self) -> None:
        """A refreshed active group makes the viewer available immediately."""
        skill = _make_skill("repair_skill")
        skill.markdown = "# Repair"
        loader = MockSkillLoader([skill])
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup("repair", "Repair", skills_or_loaders=[loader]),
                ToolGroup(
                    "other",
                    "Other",
                    skills_or_loaders=[_make_skill("other_skill")],
                ),
            ],
        )
        state = AgentState()
        state.tool_context.activated_groups = ["repair"]
        call = ToolCallBlock(
            id="refreshed",
            name="Skill",
            input=json.dumps({"skill": skill.name}),
        )
        with patch.object(
            loader,
            "list_skills",
            side_effect=[[], [skill], [skill]],
        ) as listing:
            self.assertIs(
                await toolkit.check_tool_available("Skill", ["repair"]),
                toolkit.builtin_skill_viewer.tool,
            )
            listing.side_effect = [[], [skill], [skill]]
            await self._assert_tool_call(
                toolkit,
                state,
                call,
                text=skill.markdown,
                chunk_state=ToolResultState.RUNNING,
                response_state=ToolResultState.SUCCESS,
            )

    async def test_inactive_single_skill_group_reports_actual_group(
        self,
    ) -> None:
        """The activation hint names the group needed to read the skill."""
        skill = _make_skill("repair_skill")
        skill.markdown = "# Repair Skill\nUse this for repair tasks."
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup("repair", "Repair", skills_or_loaders=[skill]),
            ],
        )
        state = await self._assert_inactive_skill(
            toolkit,
            "ToolGroupInactiveError: The tool 'Skill' in group 'repair' "
            "is currently inactive. You should first activate the group "
            "by calling the 'reset_tools' tool.",
        )
        await self._assert_repair_activation(toolkit, state, skill)

    async def test_inactive_multiple_skill_groups_lists_only_skill_groups(
        self,
    ) -> None:
        """The hint directs the agent to the requested skill's group."""
        skill = _make_skill("repair_skill")
        skill.markdown = "# Repair"
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    "repair",
                    "Repair",
                    skills_or_loaders=[MockSkillLoader([skill])],
                ),
                ToolGroup("billing", "Billing tools without skills"),
                ToolGroup(
                    "analytics",
                    "Analytics",
                    skills_or_loaders=[_make_skill("analytics_skill")],
                ),
            ],
        )
        state = await self._assert_inactive_skill(
            toolkit,
            "ToolGroupInactiveError: The tool 'Skill' has skills in "
            "inactive groups ('repair', 'analytics'). Use 'reset_tools' "
            "to activate the group that provides the requested skill.",
        )
        await self._assert_repair_activation(toolkit, state, skill)

    async def test_custom_skill_tool_in_inactive_group_reports_its_own_group(
        self,
    ) -> None:
        """A custom tool named Skill in an inactive group reports its own
        group rather than builtin skill groups."""

        class _CustomSkillTool(ToolBase):
            name = "Skill"
            description = "Custom Skill tool"
            input_schema = {"type": "object", "properties": {}}
            is_concurrency_safe = True
            is_read_only = True

            async def check_permissions(
                self,
                tool_input: dict,
                context: PermissionContext,
            ) -> PermissionDecision:
                """Allow custom tool."""
                return PermissionDecision(
                    behavior=PermissionBehavior.ALLOW,
                    message="allowed",
                )

            async def call(self) -> ToolChunk:
                """Return placeholder."""
                return ToolChunk(content=[])

        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    name="repair",
                    description="Repair tools",
                    skills_or_loaders=[
                        MockSkillLoader([_make_skill("repair_skill")]),
                    ],
                ),
                ToolGroup(
                    name="custom_tools",
                    description="Custom tools",
                    tools=[_CustomSkillTool()],
                ),
            ],
        )

        await self._assert_inactive_skill(
            toolkit,
            "ToolGroupInactiveError: The tool 'Skill' in group "
            "'custom_tools' is currently inactive. You should first "
            "activate the group by calling the 'reset_tools' tool.",
        )
