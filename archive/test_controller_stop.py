import unittest
from types import SimpleNamespace
from unittest.mock import patch
from agent.assessment_judge import LLMAssessment
from agent.controller import ResearchController
from agent.shared_state import ResearchState

class ControllerStopTests(unittest.TestCase):
    def test_successful_stop_validates(self):
        state=ResearchState(research_question='Test question',plan={'research_question':'Test question','reasoning':'Test plan','subquestions':[{'id':'SQ1','question':'Test subquestion'}],'search_queries':[{'query':'test query','subquestion_ids':['SQ1']}]},publications=[{'publication_id':p,'title':p,'relevance_score':3} for p in ('P1','P2')],publication_mappings={'SQ1':['P1','P2']},mapping_assessed_ids=['P1','P2'],pending_search_queries=[{'subquestion_id':'SQ1','subquestion_ids':['SQ1'],'query':'test query'}]).model_dump()
        llm=LLMAssessment(plan_justification='No new directions',synthesised_findings_gaps='Evidence addresses the subquestion.',focused_gap_question=None,gap_justification='',supporting_publication_ids=[],search_refinements=[])
        with patch('agent.controller.search_openalex',return_value=[]),patch('agent.assessment_judge.client.responses.parse',return_value=SimpleNamespace(output_parsed=llm)),patch('agent.controller.write_report',return_value='Mock report'):
            result=ResearchController().run('Test question',state)
        validated=ResearchState.model_validate(result)
        self.assertEqual(validated.execution.status,'evidence_sufficient')
        self.assertEqual(validated.assessment_results['decision'],'stop')
        self.assertEqual(ResearchState.model_validate_json(validated.model_dump_json()).execution.status,'evidence_sufficient')

if __name__=='__main__': unittest.main()
