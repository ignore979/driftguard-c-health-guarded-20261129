import json
import unittest

from zhixun.policy_context import score_messages


class ScorePolicyTests(unittest.TestCase):
    def test_minimum_context_preserves_decision_fields(self):
        payload={
            'dataset':'A','round':3,'eligible':True,'host_vote':'accept','violations':[],
            'parent':{'macro_f1':.8},'candidate':{'macro_f1':.9},'history':[{'large':'value'}],
        }
        messages=score_messages(payload)
        user=json.loads(messages[1]['content'])
        self.assertEqual(set(user),{'dataset','round','eligible','host_vote','violations'})
        self.assertLess(sum(len(message['content']) for message in messages),300)

    def test_reject_and_invalid_payload(self):
        messages=score_messages({'dataset':'B','round':1,'eligible':False,'host_vote':'reject','violations':['rmse']})
        self.assertFalse(json.loads(messages[1]['content'])['eligible'])
        with self.assertRaises(ValueError):
            score_messages({'dataset':'A','round':1,'eligible':1,'host_vote':'accept','violations':[]})


if __name__=='__main__':unittest.main()
