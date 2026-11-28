import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from udemy_learn.multiple_agent.manager_agent import parallel_research


class ParallelResearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_runs_research_roles_concurrently_and_combines_findings(self) -> None:
        started_workers: set[str] = set()
        all_workers_started = asyncio.Event()

        async def worker_result(name: str, result: str) -> str:
            started_workers.add(name)
            if len(started_workers) == 3:
                all_workers_started.set()
            await asyncio.wait_for(all_workers_started.wait(), timeout=1)
            return result

        async def research_result(*args: object) -> str:
            return await worker_result("research", "Facts")

        async def requirements_result(*args: object) -> str:
            return await worker_result("requirements", "Criteria")

        async def edge_case_result(*args: object) -> str:
            return await worker_result("edge_cases", "Boundaries")

        with (
            patch(
                "udemy_learn.multiple_agent.manager_agent.research_worker",
                new_callable=AsyncMock,
                side_effect=research_result,
            ) as research,
            patch(
                "udemy_learn.multiple_agent.manager_agent.requirements_worker",
                new_callable=AsyncMock,
                side_effect=requirements_result,
            ) as requirements,
            patch(
                "udemy_learn.multiple_agent.manager_agent.edge_case_worker",
                new_callable=AsyncMock,
                side_effect=edge_case_result,
            ) as edge_cases,
        ):
            result = await parallel_research("Do the task", object(), "test-model")

        self.assertEqual(len(started_workers), 3)
        research.assert_awaited_once()
        requirements.assert_awaited_once()
        edge_cases.assert_awaited_once()
        self.assertIn("General research:\nFacts", result)
        self.assertIn("Requirements analysis:\nCriteria", result)
        self.assertIn("Edge-case analysis:\nBoundaries", result)


if __name__ == "__main__":
    unittest.main()
