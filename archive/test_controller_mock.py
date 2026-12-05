import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tests.test_assessment_mock import CASES, publications, make_plan
from agent.assessment_judge import AssessmentResult
from agent.controller import ResearchController
from agent.planner import PlanRevision, Subquestion, SearchQuery

CASES={c['name']:c for c in CASES}
def state_for(name):
    c=CASES[name]
    return dict(research_question=make_plan().research_question,plan=make_plan().model_dump(),plan_history=[],publication_mappings=copy.deepcopy(c['publication_mappings']),publications=publications(c),mapping_assessed_ids=[],search_history=[],pending_search_queries=[],assessment_results={},execution={'iteration':0,'status':'running'})
def assessment(name): return AssessmentResult.model_validate(CASES[name]['expected_assessment_result'])

class ControllerMockTests(unittest.TestCase):
    def setUp(self): self.controller=ResearchController()
    def test_refinement(self):
        state=state_for('refine_search')
        self.controller.handle_search_refinement(state,assessment('refine_search'))
        self.assertEqual(state['pending_search_queries'][0]['subquestion_ids'],['SQ2'])
    def test_stop(self):
        self.assertEqual(assessment('stop').decision,'stop')
        self.assertIsNone(assessment('stop').focused_gap_question)
    def test_revision_and_combined(self):
        for name in ('revise_plan','combined_revision_and_refinement'):
            with self.subTest(name=name):
                state=state_for(name); original=copy.deepcopy(state['publications']); old=copy.deepcopy(state['publication_mappings'])
                revision=PlanRevision(action='add',justification='Distinct direction',proposed_subquestions=[Subquestion(id='SQ3',question='How does remote work affect promotion equity?')],search_queries=[SearchQuery(query='remote work promotion equity',subquestion_ids=['SQ3'])])
                def screen(**kwargs):
                    self.assertEqual([s['id'] for s in kwargs['subquestions']],['SQ3'])
                    return SimpleNamespace(results=[SimpleNamespace(publication_id=p['publication_id'],mapped_subquestion_ids=['SQ3'] if p['publication_id']=='P5' else []) for p in kwargs['publications']])
                with patch('agent.controller.revise_research_plan',return_value=revision) as planner,patch('agent.controller.evaluate_screening_batch',side_effect=screen):
                    self.controller.handle_plan_revision(state,assessment(name))
                self.assertEqual(planner.call_args.kwargs['focused_gap_question'],assessment(name).focused_gap_question)
                self.assertEqual(state['publications'],original)
                self.assertEqual(state['publication_mappings']['SQ3'],['P5'])
                for sqid in old: self.assertEqual(state['publication_mappings'][sqid],old[sqid])
                self.assertTrue(any('SQ3' in q['subquestion_ids'] for q in state['pending_search_queries']))
                if name.startswith('combined'):
                    self.controller.handle_search_refinement(state,assessment(name))
                    self.assertEqual({i for q in state['pending_search_queries'] for i in q['subquestion_ids']},{'SQ2','SQ3'})
    def test_shared_query_mapping(self):
        state=state_for('stop')
        state['plan']['search_queries']=[{'query':'shared remote work effects','subquestion_ids':['SQ1','SQ2']}]
        self.controller.queue_plan_queries(state)
        self.assertEqual(len(state['pending_search_queries']),1)
        self.assertEqual(state['pending_search_queries'][0]['subquestion_ids'],['SQ1','SQ2'])

if __name__=='__main__': unittest.main()
