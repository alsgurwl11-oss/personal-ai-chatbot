Personal AI Chatbot
Llama 3 8B · PEFT/LoRA · Ollama · LangServe · Streamlit Cloud
개인 프로필을 기반으로 질문에 답하고, 일반 상식 질의응답과 이전 대화의 번역까지 지원하는 개인화 AI 챗봇입니다. Llama 3 8B에 소규모 개인 Q&A 데이터셋으로 PEFT(LoRA) 학습을 적용하고, Ollama로 로컬 추론을 수행했습니다. 이후 LangServe API와 인증 게이트웨이를 구성하여 Streamlit Community Cloud에 배포하고 실제 요청 경로를 검증했습니다.
> **프로젝트 상태:** 대학 수업 과제로 개발·시연 완료. 클라우드 UI는 로컬 추론 서버에 의존하므로 PC의 Ollama/LangServe/Gateway/ngrok이 종료되면 생성형 AI 응답은 동작하지 않습니다. 공개 저장소에는 개인정보, 인증 토큰, 학습 데이터 및 모델 가중치를 포함하지 않습니다.
1. 프로젝트 개요
항목	내용
프로젝트명	Personal AI Chatbot
언어 / UI	Python / Streamlit
기본 모델	Meta Llama 3 8B
개인화 학습	PEFT, LoRA, Unsloth, Hugging Face Datasets
학습 환경	Google Colab GPU
로컬 추론	Ollama, GGUF(Q4_K_M)
API	FastAPI, LangServe, LangChain Ollama
외부 연결 / 배포	ngrok HTTPS, Streamlit Community Cloud, GitHub
개발 환경	Windows, Anaconda
개발 목표
기본 LLM의 일반 지식 응답과 등록된 개인 정보 질의응답을 구분합니다.
개인 정보는 검색 가능한 TXT/CSV 자료에 근거하도록 하고, 필요 시 개인화 모델을 활용합니다.
대화 히스토리를 이용해 직전 AI 답변을 번역합니다.
로컬 모델을 LangServe API를 통해 클라우드 UI에서 호출하는 흐름을 구현합니다.
2. 주요 기능
기능	구현 내용
개인 정보 질의응답	프로필 TXT와 Q&A CSV를 검색해 관련 항목에 답변
일반 상식	기본 `llama3:latest`를 이용한 생성형 응답
PEFT 모델	`llama3-personal-fixed:latest`를 이용한 개인화 응답 생성 경로
질문 라우팅	키워드 및 질문 문맥으로 개인 정보 / 일반 질문 경로 분기
대화 기록	Streamlit 세션에 메시지 히스토리 유지
문맥 번역	직전 AI 답변의 영어·한국어 번역 및 역번역
데이터 부재 처리	미등록 정보에 대한 안내 및 잘못된 추측 억제
Cloud 데이터 설정	Streamlit Secrets의 `profile_text`, `csv_text` 활용; 로컬에서는 파일 사용
인증 기반 모델 연결	Cloud → ngrok → Gateway → LangServe → Ollama
3. 실행 화면
개인 정보 질의응답
![개인 정보 질문 시연](screenshots/personal_chat.png)
일반 질문과 이전 답변 번역
![일반 지식 및 번역 시연](screenshots/general_translation.png)
미등록 정보 처리
![미등록 정보 처리 시연](screenshots/privacy_handling.png)
![최종 통합 시연 화면](screenshots/final_demo.png)

Streamlit Cloud 챗봇과 LangServe API 서버, ngrok 터널을 연결한 최종 시연 화면입니다.

개인정보 검색, 일반 상식 질의응답, 이전 답변의 영어·한국어 번역 기능을 구현하고, LangServe의 `200 OK` 로그를 통해 API 연동을 확인했습니다.
> 스크린샷은 과제 개발 당시의 시연 화면입니다. 최신 코드와 UI 문구는 일부 다를 수 있습니다. 이미지를 공개하기 전에 개인 식별 정보가 남아 있지 않은지 확인해야 합니다.
4. 최종 시스템 구조
```text
사용자 브라우저
     |
     v
Streamlit Community Cloud (chatbot.py)
     |-- 질문 분류 / 대화 히스토리 / 개인 정보 검색
     |-- 개인 데이터: Streamlit Secrets (Cloud) 또는 로컬 TXT/CSV
     |
     | 생성형 모델 호출: HTTPS + Bearer token
     v
ngrok HTTPS 도메인
     |
     v
FastAPI 인증 게이트웨이 (ollama_gateway_langserve.py, 127.0.0.1:8765)
     |-- /api/chat       -> LangServe /llm/invoke
     |-- /api/generate   -> LangServe /peft/invoke
     v
LangServe (langserve_final.py, 127.0.0.1:8000)
     |-- /llm  -> 기본 Llama 3 8B
     |-- /peft -> 개인화 Llama 3 8B
     v
Ollama (127.0.0.1:11434)
```
중요: 등록된 개인정보에 대한 직접 검색 응답은 모델 API 호출 없이 생성될 수 있습니다. 따라서 모든 사용자 질문이 LangServe에 기록되지는 않습니다. 일반 지식 질문처럼 모델이 필요한 요청에서 LangServe의 `/llm/invoke` 호출(`200 OK`)을 확인했습니다.
보안상 ngrok에는 LangServe의 8000번 포트가 아니라 인증 게이트웨이 8765번 포트만 연결했습니다. 이 구조는 수업 시연용이며, 공개 프로덕션 서비스 수준의 접근 제어·사용량 제한·모니터링을 모두 갖춘 구성은 아닙니다.
5. 모델 학습 과정
데이터셋 구성: 개인 정보 기반 질문·답변 33개를 정리하고 비공개 Hugging Face 데이터셋으로 관리했습니다.
모델 로딩: Google Colab GPU 환경에서 Unsloth 기반 Llama 3 8B 4비트 모델을 불러왔습니다.
LoRA 학습: 전체 가중치 재학습 대신 LoRA 어댑터를 적용했습니다.
모델 변환: 학습 모델을 GGUF Q4_K_M으로 변환했습니다.
로컬 배포: Ollama에 개인화 모델을 등록하고 API 호출 흐름을 구성했습니다.
학습 설정 (개발 기록)
설정	값
LoRA Rank	16
LoRA Alpha	16
Learning rate	0.0002
Max steps	30
Batch size	2
Gradient accumulation	4
모델 가중치와 학습 데이터는 본 저장소에서 제공하지 않습니다. `Modelfile`은 개발 PC의 GGUF 파일 경로에 의존할 수 있으므로, 다른 환경에서 재현하려면 `FROM` 경로를 해당 환경의 실제 파일 위치로 바꿔야 합니다.
6. 설치 및 실행
사전 요구사항
Windows + Anaconda 또는 호환되는 Python 환경
Ollama와 `llama3:latest` 모델
별도로 준비한 `llama3-personal-fixed:latest` 모델
LangServe, LangChain Ollama, FastAPI, Uvicorn, HTTPX
외부 접속 시 ngrok 계정 및 인증 토큰
① Ollama 준비
```powershell
ollama list
ollama pull llama3
```
개인화 모델은 비공개로 보관된 GGUF 파일 및 환경에 맞게 수정한 Modelfile로 별도 등록해야 합니다.
```powershell
ollama create llama3-personal-fixed -f Modelfile
```
② LangServe 실행 (새 터미널)
```bat
conda activate langserve_chatbot
cd /d C:\AI_Chatbot
python -m uvicorn langserve_final:app --host 127.0.0.1 --port 8000
```
로컬 확인: `http://127.0.0.1:8000/docs` — `/llm/invoke`, `/peft/invoke` 경로.
③ 인증 Gateway 실행 (새 터미널)
```bat
conda activate langserve_chatbot
cd /d C:\AI_Chatbot
set GATEWAY_TOKEN=<YOUR_PRIVATE_TOKEN>
python -m uvicorn ollama_gateway_langserve:app --host 127.0.0.1 --port 8765
```
`GATEWAY_TOKEN`은 외부에 공개하지 않으며, Streamlit Cloud의 `ollama_gateway_token`과 동일해야 합니다.
④ ngrok 실행 (새 터미널)
```bat
ngrok http 8765
```
ngrok에서 받은 실제 HTTPS `Forwarding` 주소를 Streamlit Cloud Secrets의 `ollama_gateway_url`에 등록합니다. 터널을 새로 실행했을 때 주소가 변경될 수 있으므로 확인이 필요합니다.
⑤ Streamlit 실행
Cloud: GitHub 저장소의 `chatbot.py`를 메인 파일로 배포합니다. Secrets에는 아래 키가 필요합니다. 실제 값은 저장소에 업로드하지 않습니다.
```toml
profile_text = """<PRIVATE_PROFILE_TEXT>"""
csv_text = """inputs,response
<PRIVATE_QA_CSV_ROWS>"""
ollama_gateway_url = "https://<YOUR-NGROK-DOMAIN>"
ollama_gateway_token = "<YOUR_PRIVATE_TOKEN>"
```
로컬: 동일한 코드에서 Secrets가 없으면 `data/profile.txt` 및 `data/indata_kor.csv`를 읽도록 구현했습니다.
```bat
conda activate chatbot
cd /d C:\personal-ai-chatbot
streamlit run chatbot.py
```
참고: `requirements.txt`는 Streamlit Cloud UI 실행용 의존성 목록입니다. 별도 LangServe 서버에는 추가 Python 패키지가 필요하며, 환경별 버전은 테스트 후 고정해야 합니다.
7. 주요 파일
```text
personal-ai-chatbot/
├── chatbot.py                    # 최종 Streamlit 앱
├── langserve_final.py            # LangServe /llm 및 /peft API
├── ollama_gateway_langserve.py   # 인증 Gateway /api/chat, /api/generate
├── app.py                        # 초기 개발 코드
├── build_db.py                   # 초기 검색 DB 구성 코드
├── build_qa_db.py                # 초기 Q&A DB 구성 코드
├── Modelfile                     # 로컬 모델 등록 설정(경로 수정 필요)
├── requirements.txt              # Cloud UI 의존성
├── screenshots/                  # 비식별화된 시연 이미지
├── .gitignore
└── README.md
```

## 8. 테스트 및 문제 해결

초기 개발 과정에서는 ChromaDB 기반 검색을 실험했으며, 최종 애플리케이션에서는 TXT/CSV 기반 개인정보 검색과 LLM 호출을 조합하는 방식으로 개선했습니다.

개발 과정에서는 오류를 재현하고 원인을 분석한 뒤, 코드를 수정하고 회귀 테스트를 반복했습니다.

### 8.1 주요 오류 및 해결 과정

| 발생한 문제 | 원인 및 개선 내용 |
|---|---|
| 개인정보 질문과 일반 상식 응답 혼합 | 질문 유형에 따라 개인정보 검색과 일반 LLM 호출 경로를 분리 |
| 잘못된 개인정보 검색 | 카테고리 분류 및 키워드 처리 로직 개선 |
| PEFT 모델에서 프롬프트 템플릿 노출 | 생성 프롬프트와 모델 호출 방식 수정 |
| 등록되지 않은 개인정보 추측 | 미등록 정보 처리 로직 추가 |
| 나이 계산 오류 | 생년월일 기반 계산 로직 보완 |
| 이전 답변 번역 및 역번역 오류 | 대화 히스토리 참조 로직 수정 및 재시험 |
| Streamlit Cloud에서 개인정보 파일 누락 | Streamlit Secrets를 이용한 데이터 로딩 방식 적용 |
| 클라우드에서 Ollama 모델 연결 실패 | ngrok 도메인 및 Gateway 인증 설정 개선 |
| LangServe 실제 연결 여부 확인 | `/llm/invoke` 요청 로그와 HTTP 200 OK 응답 확인 |

### 8.2 기능 테스트 결과

| 테스트 구분 | 결과 |
|---|---|
| 최초 통합 기능 테스트 | 12건 중 9건 정상, 3건 오류 |
| 오류 수정 후 집중 재시험 | 5건 중 5건 정상 |
| 최종 시연 | 개인정보 검색, 일반 질문, 번역 및 역번역 기능 동작 확인 |
| LangServe API 연동 | `/llm/invoke` 요청 및 HTTP 200 OK 확인 |

> 위 테스트 수치는 개발 단계의 기록이며, 전체 기능에 대한 자동화 테스트 통과율을 의미하지 않습니다.

### 8.3 최종 검증 결과

최종적으로 다음과 같은 기능을 검증했습니다.

- 개인정보 기반 질의응답
- Llama3 기반 일반 상식 질의응답
- 이전 대화 내용을 활용한 영어 번역 및 한국어 역번역
- Streamlit Cloud를 통한 웹 애플리케이션 실행
- ngrok과 Gateway를 통한 로컬 서버 연결
- LangServe API 요청 및 정상 응답 확인

---

## 9. 개발을 통해 배운 점

이번 프로젝트를 통해 LLM을 단순히 호출하는 것과 실제 사용 가능한 AI 애플리케이션으로 구현하는 것의 차이를 경험했습니다.

### 9.1 모델 학습과 애플리케이션 개발

Llama3 8B 모델에 PEFT(LoRA) 기법을 적용하여 개인화 모델을 학습하고, GGUF 양자화 및 Ollama를 활용해 로컬 추론 환경을 구축했습니다.

이를 통해 모델 학습뿐 아니라 추론 환경 구성과 실제 서비스 연동 과정의 중요성을 이해했습니다.

### 9.2 응답 정확도 및 안정성 개선

모델이 모든 정보를 직접 생성하도록 하기보다는, 등록된 개인정보를 검색하여 확인 가능한 데이터를 기반으로 답변하도록 설계했습니다.

일반 상식 질문은 별도의 LLM 처리 경로를 사용하여 개인정보와 일반 지식이 혼합되는 문제를 줄였습니다.

또한 대화 히스토리를 활용한 번역 기능을 구현하면서 문맥 유지와 예외 처리의 중요성을 확인했습니다.

### 9.3 API 연동과 클라우드 배포

LangServe와 FastAPI를 이용하여 LLM 호출 API를 구성하고, ngrok을 활용해 로컬 서버와 Streamlit Cloud를 연결했습니다.

이 과정에서 다음과 같은 개발 경험을 얻었습니다.

- REST API 기반 서버 구성
- LangServe를 이용한 LLM API 제공
- Gateway 인증 및 요청 전달
- Streamlit Cloud 배포
- 로컬 환경과 클라우드 환경의 차이 이해
- 서버 로그 분석을 통한 오류 해결

### 9.4 소프트웨어 테스트의 중요성

프로젝트 개발 과정에서 발생한 오류를 재현하고, 원인을 분석한 뒤 수정 및 재시험하는 과정을 반복했습니다.

특히 정상 동작 여부뿐 아니라 잘못된 개인정보 검색, 번역 오류, 서버 연결 실패 등 다양한 예외 상황을 확인하면서 소프트웨어 품질 관리의 중요성을 경험했습니다.

---

## 10. 보안 및 프로젝트 보관 범위

### 10.1 개인정보 보호

본 공개 GitHub 저장소에는 실제 개인정보 원본 파일, 비공개 Q&A 데이터셋, API 인증 토큰 및 학습 모델 가중치를 포함하지 않습니다.

개인정보는 별도로 관리하며, Streamlit Cloud에서는 Secrets 기능을 활용하여 GitHub 소스코드와 분리했습니다.

다만 공개 웹 애플리케이션이 실제 개인정보를 답변하도록 설정되어 있다면 외부 사용자에게 정보가 노출될 수 있으므로 접근 제한이 필요합니다.

### 10.2 인증 정보 관리

API Gateway 인증 토큰은 Python 코드에 직접 작성하지 않고 환경변수로 관리했습니다.

또한 `.gitignore`는 새로운 파일의 추적을 제한하는 기능이므로, 과거 Git 기록에 포함된 민감정보를 자동으로 삭제하지는 않습니다.

유출 가능성이 있는 인증 토큰은 폐기하고 새로 발급해야 합니다.

### 10.3 모델 및 데이터 보관

GGUF 모델 파일과 비공개 학습 자료는 GitHub 저장소에 포함하지 않습니다.

따라서 해당 자료는 필요한 경우 별도 비공개 저장소 또는 외부 저장장치에 백업해야 합니다.

### 10.4 서비스 운영상의 한계

현재 AI 추론 서버는 개인 PC에서 실행되는 로컬 기반 구조입니다.

Streamlit Cloud는 웹 인터페이스를 제공하지만, 실제 AI 모델 호출을 위해서는 다음 구성 요소가 실행 중이어야 합니다.

- Ollama 모델 서버
- LangServe API 서버
- 인증 Gateway
- ngrok 터널

로컬 서버를 종료하면 Streamlit Cloud 화면은 유지되더라도 실시간 LLM 응답 기능은 사용할 수 없습니다.

---

**Personal AI Chatbot — Llama3 8B · PEFT/LoRA · LangServe · Streamlit Cloud**
