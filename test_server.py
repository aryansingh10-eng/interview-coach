import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import server

FEEDBACK={'relevance':4,'accuracy':3,'clarity':4,'depth':2,'strengths':['Clear explanation'],'improvements':['Add an example'],'example_answer':'An example answer.','next_question':'Why does it matter?'}
class InterviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.old=server.DB; server.DB=os.path.join(self.tmp.name,'test.db')
        self.patcher=patch('server.model_call',side_effect=lambda task,payload: {'question':'What is an API?'} if task=='start' else FEEDBACK.copy()); self.patcher.start(); self.searchpatch=patch('server.web_references',return_value=[]); self.searchpatch.start()
    def tearDown(self): self.searchpatch.stop(); self.patcher.stop(); server.DB=self.old; self.tmp.cleanup()
    def start(self): return server.start({'role':'Backend developer','level':'Beginner','kind':'Technical','count':3,'context':''})
    def test_sessions_are_isolated_and_complete(self):
        a=self.start(); b=self.start()
        for _ in range(5): result=server.answer(a['session_id'],{'answer':'An API lets applications communicate.'})
        self.assertTrue(result['complete']); self.assertEqual(len(result['turns']),5)
        self.assertEqual(len(server.get_session(b['session_id'])[0]['turns']),0)
        with self.assertRaises(ValueError): server.answer(a['session_id'],{'answer':'again'})
    def test_exactly_five_questions_and_final_answer(self):
        a=self.start()
        self.assertEqual(a['setup']['count'],5)
        for i in range(4):
            result=server.answer(a['session_id'],{'answer':'An API allows communication.'})
            self.assertFalse(result['complete'])
            self.assertIsNotNone(result['question'])
        result=server.answer(a['session_id'],{'answer':'Fifth answer.'})
        self.assertTrue(result['complete'])
        self.assertIsNone(result['question'])
        self.assertEqual(len(result['turns']),5)
        with self.assertRaises(ValueError): server.answer(a['session_id'],{'answer':'Sixth answer.'})
    def test_request_cannot_change_question_count(self):
        a=server.start({'role':'Developer','level':'Beginner','kind':'Technical','count':8})
        self.assertEqual(a['setup']['count'],5)
    def test_failure_does_not_save_answer(self):
        a=self.start()
        with patch('server.model_call',side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError): server.answer(a['session_id'],{'answer':'hello'})
        self.assertEqual(server.get_session(a['session_id'])[0]['turns'],[])
    def test_validation(self):
        a=self.start()
        with self.assertRaises(ValueError): server.answer(a['session_id'],{'answer':' '})
        with self.assertRaises(RuntimeError): server.validate_model('answer',{'relevance':10})
        with self.assertRaises(ValueError): server.start({'role':'','level':'Beginner','kind':'Technical','count':3})
    def test_expression_rejects_invalid_image(self):
        with self.assertRaises(ValueError): server.analyze_expression('not an image')
        with self.assertRaises(ValueError): server.analyze_expression('data:image/jpeg;base64,YWJj')
    def test_expression_request(self):
        import io
        image='data:image/jpeg;base64,/9j/AA=='
        response={'choices':[{'message':{'content':json.dumps({'observation':'Mouth appears relaxed.','suggestion':'Use this as a snapshot only.'})}}]}
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self,*args): self.close()
        with patch.dict(os.environ,{'GROQ_API_KEY':'test-key'}), patch('server.urllib.request.urlopen',return_value=Response(json.dumps(response).encode())):
            result=server.analyze_expression(image)
        self.assertIn('relaxed',result['observation'])
    def test_speech_transcription(self):
        import io
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self,*args): self.close()
        with patch.dict(os.environ,{'GROQ_API_KEY':'test-key'}), patch('server.urllib.request.urlopen',return_value=Response(b'{"text":"hello there"}')) as call:
            result=server.transcribe_audio({'audio':'data:audio/webm;base64,YWJj','duration':2})
        self.assertEqual(result['words_per_minute'],60)
        self.assertIn(b'whisper-large-v3',call.call_args.args[0].data)
        self.assertEqual(call.call_args.args[0].get_header('User-agent'),'InterviewCoach/1.0')
    def test_invalid_speech(self):
        with self.assertRaises(ValueError): server.transcribe_audio({'audio':'invalid','duration':2})
        with self.assertRaises(ValueError): server.transcribe_audio({'audio':'data:audio/webm;base64,YWJj','duration':200})
    def test_automatic_frames(self):
        import io
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self,*args): self.close()
        data={'choices':[{'message':{'content':json.dumps({'observation':'Face visible in sampled frames.','suggestion':'Lighting is clear.'})}}]}
        frames=[{'image':'data:image/jpeg;base64,/9j/AA==','seconds':0},{'image':'data:image/jpeg;base64,/9j/AA==','seconds':5}]
        with patch.dict(os.environ,{'GROQ_API_KEY':'test-key'}), patch('server.urllib.request.urlopen',return_value=Response(json.dumps(data).encode())) as call:
            result=server.analyze_frames(frames)
        self.assertEqual(result['sample_times'],[0,5])
        body=json.loads(call.call_args.args[0].data)
        self.assertEqual(sum(x['type']=='image_url' for x in body['messages'][1]['content']),2)
        with self.assertRaises(ValueError): server.analyze_frames(frames*2)
    def test_visual_observations_persist(self):
        a=self.start(); visual={'observation':'Face visible.','suggestion':'Lighting is clear.','sample_times':[0,5]}
        result=server.answer(a['session_id'],{'answer':'My answer','visual':visual})
        self.assertEqual(result['turns'][0]['visual']['frame_count'],2)
        self.assertEqual(server.get_session(a['session_id'])[0]['turns'][0]['visual']['observation'],'Face visible.')
    def test_reference_evidence_must_match_exact_excerpt(self):
        sources=[{'title':'Official','url':'https://example.org','excerpt':'Indexes help databases find rows faster.'}]
        result={'reference_checks':[{'concept':'Indexes','status':'covered','rationale':'It mentions indexes','source_quote':'Indexes help databases find rows faster.'},{'concept':'Fake','status':'covered','rationale':'x','source_quote':'invented text'}]}
        checks=server.evidence_report(result,sources)
        self.assertEqual(len(checks),1)
        self.assertEqual(checks[0]['source_title'],'Official')
    def test_retrieve_reference_and_unmatched(self):
        import io
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self,*args): self.close()
            def geturl(self): return 'https://www.postgresql.org/docs/current/indexes-intro.html'
        html=b'<html><main><p>Database indexes speed up database index queries by allowing the database to locate rows faster. Indexes also add overhead when the database is updated.</p></main></html>'
        with patch('server.urllib.request.urlopen',return_value=Response(html)):
            refs=server.retrieve_reference('Explain database indexing and database index queries')
        self.assertEqual(len(refs),1)
        self.assertIn('Indexes',refs[0]['excerpt'])
        self.assertEqual(server.retrieve_reference('Tell me about a leadership challenge'),[])
    def test_no_reference_marked_explicitly(self):
        a=self.start()
        result=server.answer(a['session_id'],{'answer':'A test answer'})
        self.assertEqual(result['turns'][0]['feedback']['source_status'],'no_reference')
    def test_web_search_retrieves_allowed_sources(self):
        self.searchpatch.stop()
        import io
        class Response(io.BytesIO):
            headers=__import__('email.message',fromlist=['Message']).Message()
            headers['Content-Type']='text/html'
            def __enter__(self): return self
            def __exit__(self,*args): self.close()
        search={'choices':[{'message':{'content':'https://evil.example/steal https://docs.python.org/3/tutorial/classes.html'}}]}
        html=b'<p>Python classes provide a means of bundling data and functionality together, creating new kinds of objects and supporting inheritance.</p>'
        opener=unittest.mock.Mock(); opener.open.return_value=Response(html)
        with patch.dict(os.environ,{'GROQ_API_KEY':'test-key'}), patch('server.urllib.request.urlopen',return_value=Response(json.dumps(search).encode())) as call, patch('server.urllib.request.build_opener',return_value=opener):
            refs=server.web_references('Explain Python classes and inheritance')
        self.assertEqual(len(refs),1)
        self.assertEqual(refs[0]['url'],'https://docs.python.org/3/tutorial/classes.html')
        self.assertEqual(opener.open.call_count,1)
        self.assertEqual(call.call_args.args[0].get_header('User-agent'),'InterviewCoach/1.0')
        payload=json.loads(call.call_args.args[0].data)
        self.assertEqual(payload['tools'],[{'type':'browser_search'}])
        self.assertEqual(payload['tool_choice'],'required')
    def test_web_search_failure_returns_no_sources(self):
        self.searchpatch.stop()
        with patch.dict(os.environ,{'GROQ_API_KEY':'test-key'}), patch('server.urllib.request.urlopen',side_effect=OSError('offline')):
            self.assertEqual(server.web_references('What is an index?'),[])
    def test_password_protects_the_deployed_app(self):
        import base64
        http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        try:
            url=f'http://127.0.0.1:{http.server_port}/'
            with patch.dict(os.environ,{'APP_PASSWORD':'demo-test-password','RENDER':'true'}):
                with self.assertRaises(HTTPError) as cm: urlopen(url)
                self.assertEqual(cm.exception.code,401)
                token=base64.b64encode(b'interviewer:demo-test-password').decode()
                self.assertIn(b'Interview Coach',urlopen(Request(url,headers={'Authorization':'Basic '+token})).read())
            with patch.dict(os.environ,{'RENDER':'true','APP_PASSWORD':''}):
                with self.assertRaises(HTTPError) as cm: urlopen(url)
                self.assertEqual(cm.exception.code,401)
        finally: http.shutdown();http.server_close();thread.join()
    def test_http_endpoints(self):
        http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler); thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        try:
            base=f'http://127.0.0.1:{http.server_port}'
            self.assertIn(b'Interview Coach',urlopen(base).read())
            req=Request(base+'/api/sessions',data=json.dumps({'role':'SDE','level':'Beginner','kind':'Mixed','count':3}).encode(),headers={'Content-Type':'application/json'})
            result=json.load(urlopen(req)); self.assertEqual(result['question'],'What is an API?')
            req=Request(base+'/api/sessions/'+result['session_id']+'/answers',data=json.dumps({'answer':'test'}).encode(),headers={'Content-Type':'application/json'})
            self.assertEqual(len(json.load(urlopen(req))['turns']),1)
            with self.assertRaises(HTTPError) as cm: urlopen(base+'/not-found')
            self.assertEqual(cm.exception.code,404)
        finally: http.shutdown();http.server_close();thread.join()
if __name__=='__main__': unittest.main()
