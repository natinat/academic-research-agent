"""Offline report writer smoke test; no external output.txt required."""
import unittest
from agent.report_write import write_report

class ReportWriterTests(unittest.TestCase):
    def test_report_generation_without_api(self):
        state={
            'research_question':'How does remote work affect wellbeing?',
            'plan':{'research_question':'How does remote work affect wellbeing?', 'reasoning':'Test', 'subquestions':[{'id':'subq1','question':'What is the effect on wellbeing?'}], 'search_queries':[{'query':'remote work wellbeing','subquestion_ids':['subq1']}]},
            'publications':[{'publication_id':'P1','title':'Remote work wellbeing','relevance_score':3,'key_findings':['May influence wellbeing'],'limitations':[],'authors':[],'publication_year':2024}],
            'publication_mappings':{'subq1':['P1']},
            'assessment_results':{'decision':'refine_search','justification':'One publication','synthesised_findings_gaps':'Evidence remains limited','coverage_counts':{'subq1':1},'subquestions_needing_search':['subq1'],'suggested_search_queries':[{'query':'telework wellbeing longitudinal','subquestion_ids':['subq1']}],'focused_gap_question':None,'gap_justification':'','supporting_publication_ids':[]},
            'search_history':[],'execution':{'status':'no_new_queries','iteration':1,'api_calls':0,'tokens_used':0,'runtime_seconds':0.1,'unresolved_subquestion_ids':['subq1']},
        }
        before=state['execution'].copy()
        report=write_report(state)
        self.assertIsInstance(report,str)
        self.assertIn('Remote work',report)
        self.assertEqual(state['execution'],before)

if __name__=='__main__': unittest.main()
