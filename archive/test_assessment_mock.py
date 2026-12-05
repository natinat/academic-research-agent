import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from agent.assessment_judge import LLMAssessment, evaluate_assessment
from agent.planner import ResearchPlan, Subquestion, SearchQuery

CASES=json.loads((Path(__file__).resolve().parents[1]/'evaluation/data/mock_assessment_responses.json').read_text())['cases']

def make_plan():
    return ResearchPlan(research_question='How does remote working affect employee productivity and wellbeing?',reasoning='Explore effects.',subquestions=[Subquestion(id='SQ1',question='What impact does remote working have on employee productivity?'),Subquestion(id='SQ2',question='How does remote working affect employee mental health and wellbeing?')],search_queries=[SearchQuery(query='remote work productivity',subquestion_ids=['SQ1']),SearchQuery(query='remote work wellbeing',subquestion_ids=['SQ2'])])

def publications(case):
    ids=set(pid for values in case['publication_mappings'].values() for pid in values)
    ids.update(case['mock_llm_response']['supporting_publication_ids'])
    return [dict(publication_id=pid,title='Synthetic '+pid,relevance_score=3,key_findings=['Remote work affects workplace outcomes'],limitations=[]) for pid in sorted(ids)]

class AssessmentMockTests(unittest.TestCase):
    def test_all_scenarios(self):
        for case in CASES:
            with self.subTest(case=case['name']):
                llm=LLMAssessment.model_validate(case['mock_llm_response'])
                with patch('agent.assessment_judge.client.responses.parse',return_value=SimpleNamespace(output_parsed=llm)) as mock:
                    result=evaluate_assessment(make_plan(),publications(case),case['publication_mappings'],[])
                mock.assert_called_once()
                self.assertEqual(result.model_dump(mode='json'),case['expected_assessment_result'])

if __name__=='__main__': unittest.main()
