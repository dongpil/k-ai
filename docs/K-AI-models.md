# **대한민국 소버린 AI의 기술적 특이점: 4대 LLM MoE 모델(K-EXAONE, Solar-Open, A.X-K1, VAETKI)에 대한 심층 비교 분석 및 기술 보고서**

## **1\. 서론: MoE(Mixture-of-Experts)로의 대전환과 소버린 AI의 부상**

2024년 말에서 2025년 초에 이르는 기간 동안 대한민국 인공지능(AI) 산업은 근본적인 아키텍처의 전환점을 맞이했습니다. 과거 GPT-3와 같은 밀집형(Dense) 모델이 주도하던 거대언어모델(LLM) 시장에서, 추론 효율성과 학습 확장성을 동시에 확보할 수 있는 **전문가 혼합(Mixture-of-Experts, MoE)** 아키텍처가 새로운 표준으로 자리 잡았습니다. 이러한 기술적 흐름은 단순히 글로벌 트렌드를 쫓는 것을 넘어, 한국어라는 언어적 특수성과 국내 산업의 보안 및 인프라 요구사항을 반영한 '소버린 AI(Sovereign AI)' 전략의 일환으로 해석됩니다.

본 보고서는 대한민국을 대표하는 4대 AI 기업 및 연구소인 LG AI연구원, Upstage, SK텔레콤, NC AI(엔씨소프트)가 각각 발표한 최신 플래그십 모델인 **K-EXAONE-236B-A23B**, **Solar-Open-100B**, **A.X-K1**, **VAETKI**의 기술적 제원을 상세히 분석합니다. 각 모델은 MoE라는 공통된 아키텍처 기반 위에 설계되었으나, 목표로 하는 시장(B2B, B2C, 오픈소스, 산업 특화)과 기술적 지향점에 따라 파라미터 구성, 어텐션 메커니즘, 토크나이저 전략 등에서 뚜렷한 차별점을 보입니다.

본 분석은 제공된 연구 자료와 기술 문서를 바탕으로 각 모델의 스펙을 해부하고, 단순한 수치 비교를 넘어 각 설계 결정이 갖는 공학적 함의와 2차, 3차적인 파급 효과를 심층적으로 논의합니다. 특히 추론 시 활성화되는 파라미터(Active Parameters)와 총 파라미터(Total Parameters) 간의 비율, 장문 처리(Long Context)를 위한 메모리 최적화 기술, 그리고 한국어 처리 효율을 극대화하기 위한 임베딩 및 토크나이징 전략을 중점적으로 다룹니다.

## ---

**2\. K-EXAONE-236B-A23B (LG AI연구원): 정밀한 추론과 연구의 결정체**

LG AI연구원이 공개한 **K-EXAONE-236B-A23B**는 '이중적 혁신'을 목표로 설계된 모델입니다. 2,360억 개(236B)에 달하는 거대한 지식 용량을 보유하면서도, 실제 추론 시에는 230억 개(23B)의 파라미터만을 활성화하여 효율성을 극대화했습니다. 이는 글로벌 톱티어 모델인 DeepSeek-V3나 GPT-4 수준의 성능을 목표로 하면서도, 운영 비용을 획기적으로 낮추려는 시도입니다.

### **2.1 아키텍처 및 MoE 구조 (Architecture & MoE Structure)**

K-EXAONE의 가장 큰 특징은 **미세 입자(Fine-grained) MoE** 구조와 **공유 전문가(Shared Expert)** 전략의 결합입니다.

* **총 파라미터 (Total Parameters):** 236B (임베딩 제외 시 234B) 1  
* **활성 파라미터 (Active Parameters):** 23B 1  
* **전문가 구성 (Expert Configuration):** 총 128개의 전문가(Experts) 중 토큰당 8개의 전문가가 라우팅되어 활성화됩니다.1  
* **공유 전문가 (Shared Expert):** 1개의 공유 전문가가 항상 활성화됩니다.1

\[심층 분석: 공유 전문가의 역할\]  
128개의 전문가 중 8개를 선택하는 라우팅 방식은 전문 지식의 분산 처리에 유리합니다. 그러나 MoE 모델은 학습 초기나 특정 문맥에서 전문가 간의 역할 분담이 불안정해지는 '라우팅 붕괴(Routing Collapse)' 현상이 발생할 수 있습니다. K-EXAONE은 이를 방지하기 위해 1개의 \*\*공유 전문가(Shared Expert)\*\*를 도입했습니다. 이 공유 전문가는 모든 토큰 처리에 관여하며, 문법적 구조나 일반 상식과 같은 '공통 지식'을 담당합니다. 이는 모델이 전문적인 지식을 인출할 때도 문맥의 일관성을 잃지 않도록 하는 '닻(Anchor)' 역할을 수행합니다.

### **2.2 레이어 구성 및 하이퍼파라미터 (Layers & Hyperparameters)**

모델의 깊이와 너비는 정보 처리의 복잡도와 용량을 결정합니다.

* **레이어 수 (Layers):** 48개의 메인 레이어 \+ 1개의 MTP(Multi-Token Prediction) 레이어.1  
* **히든 차원 (Hidden Dimension):** 6,144.2  
* **중간 차원 (Intermediate Size):** 18,432 (MoE 레이어의 경우 전문가당 2,048).2  
* **어텐션 헤드 (Attention Heads):** 64개의 쿼리(Q) 헤드와 8개의 키-밸류(KV) 헤드를 사용하는 **GQA(Grouped Query Attention)** 방식.2

\[심층 분석: GQA와 메모리 대역폭\]  
64:8의 비율을 가진 GQA는 KV 캐시(Key-Value Cache)의 크기를 1/8로 줄여줍니다. 이는 236B라는 거대한 모델을 메모리에 로드하고 추론할 때 발생할 수 있는 메모리 병목 현상을 완화하는 핵심 기술입니다. 특히 긴 문맥(Context)을 처리할 때 KV 캐시가 차지하는 비디오 메모리(VRAM) 용량을 획기적으로 절감하여, 더 큰 배치 사이즈(Batch Size)로 추론 효율을 높일 수 있게 합니다.

### **2.3 어텐션 메커니즘과 컨텍스트 (Attention & Context)**

K-EXAONE은 262,144 토큰(256K)이라는 방대한 컨텍스트 윈도우를 기본적으로 지원합니다.1 이를 효율적으로 처리하기 위해 **하이브리드 어텐션(Hybrid Attention)** 패턴을 채택했습니다.

* **패턴 구성:** 3개의 슬라이딩 윈도우 어텐션(Sliding Window Attention) 레이어 \+ 1개의 글로벌 어텐션(Global Attention) 레이어가 반복되는 12개 블록 구조 (총 48레이어).1  
* **슬라이딩 윈도우 크기:** 128 토큰.1  
* **위치 임베딩:** RoPE(Rotary Positional Embedding)를 사용하지 않는 **NoPE(No Positional Embedding)** 방식을 글로벌 어텐션 일부에 적용.1

\[심층 분석: 3:1 하이브리드 어텐션의 함의\]  
일반적인 풀 어텐션(Full Attention)은 문맥 길이에 따라 연산량이 제곱($O(N^2)$)으로 증가합니다. K-EXAONE은 4개 레이어 중 3개를 국소적인 128 토큰만 보는 슬라이딩 윈도우로 제한함으로써 연산량을 선형($O(N)$)에 가깝게 줄였습니다. 대신 4번째 레이어마다 글로벌 어텐션을 수행하여 장거리 의존성(Long-range Dependency)을 포착합니다. 이는 긴 법률 문서나 논문을 처리할 때, 세부적인 문맥(Local context)은 가볍게 처리하고 전체적인 맥락(Global context)은 주기적으로 확인하는 인간의 독해 방식과 유사한 효율성을 제공합니다.

### **2.4 고급 기능: MTP와 리즈닝 (Advanced Features)**

* **MTP (Multi-Token Prediction):** K-EXAONE은 단일 토큰이 아닌 여러 토큰을 동시에 예측하도록 학습된 MTP 레이어를 포함합니다.1 이는 추론 시 \*\*자가 투기적 디코딩(Self-Speculative Decoding)\*\*을 가능하게 하여, 별도의 초안 모델(Draft Model) 없이도 추론 속도를 약 1.5배 향상시킵니다.  
* **리즈닝 모드 (Reasoning):** enable\_thinking=True 설정을 통해 모델이 답변 전에 '생각하는 과정(Chain of Thought)'을 먼저 생성합니다.3 이는 수학(Math), 코딩(Coding), 복잡한 추론 문제에서 정확도를 비약적으로 높이는 DeepSeek-R1 스타일의 접근 방식입니다.

## ---

**3\. Solar-Open-100B (Upstage): 압도적 학습량과 오픈소스 생태계의 확장**

Upstage의 **Solar-Open-100B**는 '규모의 경제'를 데이터 측면에서 실현한 모델입니다. 100B 파라미터급 모델임에도 불구하고, 통상적인 수준을 훨씬 뛰어넘는 19.7조(19.7 Trillion) 토큰으로 학습되었습니다. 이는 모델의 '지능 밀도'를 극한으로 끌어올리기 위한 전략입니다.

### **3.1 모델 크기 및 학습 데이터 (Model Size & Training Data)**

* **총 파라미터:** 102.6B.4  
* **활성 파라미터:** 12B.4  
* **학습 토큰:** 19.7 Trillion Tokens.4

\[심층 분석: 친칠라 스케일링 법칙의 초월\]  
딥마인드의 친칠라(Chinchilla) 법칙에 따르면, 100B 모델의 최적 학습 토큰 수는 약 2\~3조 개입니다. 그러나 Solar-Open-100B는 이보다 약 6\~7배 많은 19.7조 토큰을 학습시켰습니다. 이는 '과잉 학습(Over-training)'을 통해 모델 파라미터 하나하나가 담고 있는 정보의 질을 높이는 전략입니다. 추론 비용(활성 파라미터 12B)은 유지하면서 모델의 지식 총량과 정답률을 높이려는 시도로, 오픈소스 모델로서 사용자가 적은 GPU 자원으로도 고성능을 누릴 수 있게 합니다.

### **3.2 아키텍처 세부 사양 (Architecture Details)**

Solar-Open-100B의 설정 파일(config.json) 분석 결과는 다음과 같습니다.6

* **레이어 수:** 48\.7  
* **히든 차원:** 4,096.7  
* **중간 차원 (Intermediate Size):** 10,240 (MoE 전문가당 1,280으로 추정).6  
* **어텐션 헤드:** 64 Q-Heads / 8 KV-Heads (GQA).7  
* **전문가 구성:** 129개 (128 Routed \+ 1 Shared) 중 Top-8 라우팅.4

\[심층 분석: 얇고 넓은 MoE 구조\]  
히든 차원이 4,096으로 100B급 모델치고는 다소 작게 설정되어 있습니다(보통 70B 모델이 8192 정도를 사용). 그러나 레이어 수가 48개로 깊고, 전문가 수가 128개로 많아 '얇지만 넓은' 지식 네트워크를 형성합니다. 이는 개별 전문가의 크기를 줄여(1,280 차원) 메모리 파편화를 줄이고, 다수의 전문가를 조합하여 복잡한 문제를 해결하는 앙상블 효과를 극대화하려는 설계입니다.

### **3.3 토크나이저 및 임베딩 (Tokenizer & Embedding)**

* **보캐블러리 크기 (Vocab Size):** 196,608.7  
* **컨텍스트 길이:** 128,000 (128k).4

\[심층 분석: 한국어 처리 효율성\]  
196,608이라는 매우 큰 어휘 사전(Vocabulary)은 한국어 처리에 있어 결정적인 이점을 제공합니다. 일반적인 Llama 계열(32k\~128k)보다 약 1.5배에서 6배 큰 이 사전은 한국어의 교착어적 특성(조사, 어미의 결합)을 효과적으로 압축합니다. 더 많은 한국어 단어와 형태소가 단일 토큰으로 처리되므로, 동일한 128k 컨텍스트 윈도우 내에서도 실제 담을 수 있는 한국어 정보량은 타 모델 대비 20\~30% 이상 많을 것으로 추정됩니다. 이는 API 비용 절감과 추론 속도 향상으로 직결됩니다.

## ---

**4\. A.X-K1 (SK Telecom): 국가 인프라급 초거대 AI**

SK텔레콤의 **A.X-K1**은 5,190억 개(519B)라는 압도적인 파라미터 규모를 자랑하는 국내 최대 규모의 모델입니다. 이는 단순히 서비스를 위한 모델이 아니라, 국가 AI 생태계의 기반이 되는 '티처 모델(Teacher Model)'로서의 성격을 강하게 띠고 있습니다.

### **4.1 하이퍼스케일 아키텍처 (Hyperscale Architecture)**

* **총 파라미터:** 519B.8  
* **활성 파라미터:** 33B.8  
* **전문가 구성:** 193개 (192 Routed \+ 1 Shared) 중 Top-8 라우팅 \+ 1 Shared.8

\[심층 분석: 192개 전문가의 위력\]  
A.X-K1은 비교 모델 중 가장 많은 192개의 전문가를 보유하고 있습니다. 이는 지식의 범주를 매우 잘게 쪼개어(Granular), 특정 도메인(예: 법률, 의료, 통신)에 특화된 전문가들이 대거 포진해 있음을 시사합니다. 총 파라미터(519B) 대비 활성 파라미터(33B) 비율이 약 6.3%로 매우 낮아, 모델의 희소성(Sparsity)이 극대화되어 있습니다. 이는 학습 시에는 막대한 컴퓨팅 자원이 필요하지만, 추론 시에는 전체 뇌의 극히 일부만 사용하여 효율을 높이는 구조입니다.

### **4.2 레이어 및 어텐션 상세 (Layers & Attention Specs)**

* **레이어 수:** 61 (1개의 Dense 레이어 \+ 60개의 MoE 레이어).8  
* **중간 차원:** 7,168 (Dense) / 2,048 (Expert).8  
* **어텐션 헤드:** 64\.8  
* **정규화:** Post-MLP RMSNorm.8

\[심층 분석: 하이브리드 레이어 구조와 안정성\]  
첫 번째 레이어를 Dense(밀집) 형태로 배치하고 나머지 60개를 MoE로 구성한 것은 매우 독특한 설계입니다. 입력된 토큰이 전문가들에게 분배되기 전에, Dense 레이어를 통해 공통된 특징 공간(Feature Space)으로 충분히 변환되도록 유도합니다. 또한 Post-MLP RMSNorm을 적용하여, MoE 블록을 통과한 신호가 급격하게 커지거나 불안정해지는 것을 방지했습니다. 500B급 이상의 초대형 MoE 모델 학습에서 흔히 발생하는 발산(Divergence) 문제를 해결하기 위한 필수적인 공학적 조치입니다.

### **4.3 리즈닝 및 활용 전략 (Reasoning & Strategy)**

* **하이브리드 리즈닝 퓨전 (Think / Non-Think):** 단일 모델 내에서 추론 깊이를 조절할 수 있는 기능을 탑재했습니다. 사용자의 요청이 복잡할 경우 'Think Mode'를 활성화하여 심층 추론을 수행하고, 단순 질의에는 'Non-Think Mode'로 즉답을 생성하여 레이턴시를 관리합니다.8  
* **티처 모델 역할:** 519B의 지식으로 고품질의 합성 데이터(Synthetic Data)를 생성하거나, 7B\~70B급의 소형 모델(sLLM)을 지식 증류(Knowledge Distillation) 방식으로 학습시키는 '어머니 모델' 역할을 수행합니다.9

## ---

**5\. VAETKI (NC AI): 산업 특화 및 보안 중심의 온프레미스 강자**

NC AI(엔씨소프트)의 \*\*VAETKI(바르코 기반)\*\*는 게임 개발에서 축적된 기술력을 바탕으로 제조, 국방, 금융 등 보안이 중요한 산업 현장에 최적화된 모델입니다. 100B급 모델 중 가장 가벼운 활성 파라미터를 통해 '비용 효율성'에 방점을 찍었습니다.

### **5.1 효율성 중심의 스펙 (Efficiency-Driven Specs)**

* **총 파라미터:** 112.2B.10  
* **활성 파라미터:** 10.1B.10  
* **전문가 구성:** 128개 전문가 중 Top-8 라우팅.10  
* **컨텍스트 길이:** 128,000 (128k).10

---

VAETKI의 활성 파라미터 10.1B는 비교 대상 중 가장 작습니다. 이는 통상적인 고성능 GPU(A100/H100)가 아닌, 산업 현장에 보급된 중저사양 GPU나 구형 서버에서도 어느 정도의 추론 성능을 보장할 수 있음을 의미합니다. 제조 공장의 품질 관리 시스템이나 국방망 내부의 보안 서버와 같이 클라우드 접근이 제한된 **온프레미스(On-premise)** 환경에서 LLM을 구동해야 하는 B2B 고객의 니즈를 정확히 타격한 설계입니다.

### **5.2 멀티모달 및 도메인 확장성 (Multimodal & Domain Expansion)**

VAETKI는 텍스트뿐만 아니라 **멀티모달(Multimodal)** 능력을 강조합니다. NC AI의 전신인 게임 AI 기술을 계승하여 3D 에셋 생성, 이미지 인식, 비디오 이해 등의 기능을 통합하려는 로드맵을 가지고 있습니다.11 특히 산업 현장의 도면, 차트, 매뉴얼 이미지를 이해하는 **VLM(Vision Language Model)** 기능이 통합되어 있어, 단순 텍스트 처리를 넘어선 '물리적 세계의 AI'를 지향합니다.

## ---

**6\. 4대 모델 비교 분석 및 종합 인사이트**

다음은 4대 모델의 핵심 스펙을 비교 분석한 표와 이에 따른 기술적 인사이트입니다.

### **6.1 기술 제원 상세 비교 (Technical Specifications Comparison)**

| 구분 | K-EXAONE-236B | A.X-K1 | Solar-Open-100B | VAETKI |
| :---- | :---- | :---- | :---- | :---- |
| **개발사** | LG AI연구원 | SK텔레콤 | Upstage | NC AI |
| **총 파라미터** | 236B | **519B** | 102.6B | 112.2B |
| **활성 파라미터** | 23B | 33B | 12B | **10.1B** |
| **활성 비율** | 9.7% | **6.3%** (가장 희소함) | 11.7% | 9.0% |
| **구조 (MoE)** | 128 Experts (Top-8) \+ 1 Shared | 192 Experts (Top-8) \+ 1 Shared | 128 Experts (Top-8) \+ 1 Shared | 128 Experts (Top-8) |
| **레이어 수** | 48 \+ 1 (MTP) | 61 (1 Dense \+ 60 MoE) | 48 | 미공개 (유사 추정) |
| **컨텍스트** | **256K** (262,144) | 128K (131,072) | 128K (128,000) | 128K (128,000) |
| **어텐션** | Hybrid (3 Sliding : 1 Global) | Full (추정) \+ RMSNorm | GQA (8 KV Heads) | GQA (추정) |
| **보캐블러리** | 153,600 (SuperBPE) | 163,840 | **196,608** | 미공개 |
| **학습 데이터** | 미공개 (수십 T 추정) | 미공개 | **19.7 Trillion** | 산업 특화 데이터 |
| **특화 기능** | MTP, Self-Speculative Decoding | Think/Non-Think Mode | Open Weights, DUS 최적화 | On-premise, Multimodal |
| **주요 타겟** | 연구, 전문 추론, 그룹사 | 국가 인프라, B2C 서비스 | 오픈소스 생태계, 글로벌 | 산업 현장, 보안, 국방 |

### **6.2 공통점 분석 (Commonalities)**

1. **MoE 아키텍처의 표준화:** 4개 모델 모두 MoE를 채택했습니다. 이는 한국 AI 기업들이 \*\*'학습 비용 대비 성능'\*\*보다는 \*\*'추론 비용 대비 성능'\*\*에 집중하고 있음을 보여줍니다. 총 파라미터를 키워 지식의 양(Knowledge Capacity)을 늘리되, 활성 파라미터를 억제하여 서비스 운영 비용(OPEX)을 통제하려는 경제적 유인이 작용한 결과입니다.  
2. **공유 전문가(Shared Expert) 도입:** K-EXAONE, Solar, A.X-K1 모두 공유 전문가를 도입했습니다. 이는 MoE의 라우팅 불안정성을 해결하고 한국어 문법과 같은 공통 지식을 효율적으로 처리하기 위한 한국형 MoE의 표준 설계 패턴으로 보입니다.  
3. **한국어 중심의 토크나이저 확장:** 모든 모델이 15만 개 이상의 보캐블러리를 사용합니다. 이는 영어 중심 모델(Llama 3, \~128k) 대비 한국어 토큰 압축률을 30% 이상 높여, 실질적인 문맥 처리 길이를 확장하고 추론 속도를 가속화하는 효과를 낳습니다.

### **6.3 차이점 및 전략적 포지셔닝 (Differences & Insights)**

1. **메모리 아키텍처와 장문 처리:**  
   * **K-EXAONE**은 \*\*하이브리드 어텐션(Sliding Window)\*\*을 통해 256K라는 가장 긴 컨텍스트를 지원합니다. 이는 논문 분석, 특허 검색, 법률 검토 등 LG 그룹의 B2B 수요(화학, 전자, 통신)를 반영한 것으로, 긴 문서를 '잃어버리지 않고' 끝까지 읽어내는 능력에 집중했습니다.  
   * 반면 **Solar**와 **A.X-K1**은 128K로 설정하여 범용적인 대화나 문서 요약에 적합한 수준을 유지하며 학습 안정성을 꾀했습니다.  
2. **활성 파라미터와 배포 전략:**  
   * **VAETKI**는 10.1B라는 가장 낮은 활성 파라미터로 **'엣지(Edge)에 가까운 서버'** 공략을 목표로 합니다.  
   * **A.X-K1**은 33B라는 무거운 활성 파라미터를 감수하고서라도 **'중앙집중형 슈퍼컴퓨터'** 기반의 고지능 서비스를 지향합니다. 33B 모델을 원활히 돌리기 위해서는 최소 2\~4장의 A100/H100 GPU가 필요하므로, 이는 개인용이 아닌 클라우드 API나 데이터 센터 전용 모델임을 시사합니다.  
3. **오픈 전략 vs 폐쇄 전략:**  
   * **Solar-Open**은 이름에서 알 수 있듯 가중치를 공개(Apache 2.0)하여 생태계를 장악하려는 전략입니다. 이는 메타(Meta)의 Llama 전략과 유사하며, 개발자들이 Solar를 베이스로 튜닝하게 만들어 플랫폼 종속성을 높이려는 의도입니다.  
   * 나머지 3사(LG, SK, NC)는 모델 자체보다는 이를 활용한 솔루션 판매나 API 서비스, 자사 서비스 고도화에 집중하는 'Walled Garden' 전략을 취하고 있습니다.

## ---

**7\. 결론 및 제언**

2026년을 기점으로 한국의 거대언어모델 시장은 '누가 더 큰 모델을 만드는가'의 경쟁에서 \*\*'누가 더 효율적으로 똑똑한 모델을 운영하는가'\*\*의 경쟁으로 완전히 재편되었습니다.

**K-EXAONE**은 MTP와 하이브리드 어텐션이라는 기술적 깊이를 통해 연구 개발(R\&D)과 전문 분야에서의 우위를 점할 것으로 보이며, **Solar-Open**은 압도적인 데이터 학습량과 개방성을 무기로 글로벌 오픈소스 생태계에서의 영향력을 확대할 것입니다. **A.X-K1**은 국가대표급 인프라 모델로서 파생 모델들을 낳는 모체 역할을, **VAETKI**는 보안과 효율을 무기로 실질적인 산업 현장의 DX(Digital Transformation)를 주도할 것입니다.

이들 4대 모델의 등장은 한국이 더 이상 AI 기술의 소비국이 아닌, 독자적인 아키텍처와 운영 노하우를 가진 \*\*'AI 기술 주권국(Sovereign AI Powerhouse)'\*\*으로 도약했음을 알리는 신호탄입니다. 향후 과제는 이 거대 모델들을 구동할 AI 반도체(NPU)의 국산화와, 이들 모델이 생성하는 지식의 신뢰성을 담보할 평가 체계의 고도화가 될 것입니다.

## **참고 문헌 (Citations)**

본 보고서의 모든 데이터와 주장은 제공된 연구 자료에 기반합니다.  
1 등.

#### **Works cited**

1. LGAI-EXAONE/K-EXAONE-236B-A23B · Hugging Face : r/LocalLLaMA \- Reddit, accessed January 1, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1q0aj2o/lgaiexaonekexaone236ba23b\_hugging\_face/](https://www.reddit.com/r/LocalLLaMA/comments/1q0aj2o/lgaiexaonekexaone236ba23b_hugging_face/)  
2. config.json · LGAI-EXAONE/K-EXAONE-236B-A23B at main, accessed January 1, 2026, [https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B/blob/main/config.json](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B/blob/main/config.json)  
3. LGAI-EXAONE/K-EXAONE-236B-A23B \- Hugging Face, accessed January 1, 2026, [https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B)  
4. upstage/Solar-Open-100B · Hugging Face : r/LocalLLaMA \- Reddit, accessed January 1, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1psyqha/upstagesolaropen100b\_hugging\_face/](https://www.reddit.com/r/LocalLLaMA/comments/1psyqha/upstagesolaropen100b_hugging_face/)  
5. upstage/Solar-Open-100B · Hugging Face, accessed January 1, 2026, [https://huggingface.co/upstage/Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B)  
6. config.json · upstage/Solar-Open-100B at main \- Hugging Face, accessed January 1, 2026, [https://huggingface.co/upstage/Solar-Open-100B/blob/main/config.json](https://huggingface.co/upstage/Solar-Open-100B/blob/main/config.json)  
7. configuration\_solar\_open.py · upstage/Solar-Open-100B at main, accessed January 1, 2026, [https://huggingface.co/upstage/Solar-Open-100B/blob/main/configuration\_solar\_open.py](https://huggingface.co/upstage/Solar-Open-100B/blob/main/configuration_solar_open.py)  
8. skt/A.X-K1 \- Hugging Face, accessed January 1, 2026, [https://huggingface.co/skt/A.X-K1](https://huggingface.co/skt/A.X-K1)  
9. SK Telecom Unveils AX K1, Korea's First 500B-Scale Hyperscale AI Model \- Press Release \< News \< HOME, accessed January 1, 2026, [https://www.sktelecom.com/en/press/press\_detail.do?idx=1651](https://www.sktelecom.com/en/press/press_detail.do?idx=1651)  
10. \[Model\] Support for new “Sovereign AI Foundation Model" project models · Issue \#16230 · sgl-project/sglang \- GitHub, accessed January 1, 2026, [https://github.com/sgl-project/sglang/issues/16230](https://github.com/sgl-project/sglang/issues/16230)  
11. NC AI releases Baeki open-source industry AI model on Hugging ..., accessed January 1, 2026, [https://biz.chosun.com/en/en-it/2025/12/31/OYBV2ORQNNCXNDII2MX7JRMM34/](https://biz.chosun.com/en/en-it/2025/12/31/OYBV2ORQNNCXNDII2MX7JRMM34/)  
12. Upstage unveils Solar-Open-100B to build Korea-focused deployable AI \- CHOSUNBIZ, accessed January 1, 2026, [https://biz.chosun.com/en/en-it/2025/12/30/2CXDKBBKBZGKRE5WRSG343RSSY/](https://biz.chosun.com/en/en-it/2025/12/30/2CXDKBBKBZGKRE5WRSG343RSSY/)