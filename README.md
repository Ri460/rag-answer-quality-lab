# RAG Answer Quality Lab

A small retrieval-augmented question answering pipeline over 25 public NIST documents, plus an evaluation harness that measures two things: whether retrieval found the right document, and whether the answer stayed faithful to the text it was given.

The numbers below come from real runs of `src/raglab/cli.py eval`, and the failure section is what the runs actually showed.

## Live demo

**https://rag-answer-quality-lab.onrender.com**

One page: type a question, get the answer and the passages it was drawn from, each linking to the page of the PDF it came from. It is the same BM25 retriever and extractive answerer this repo measures, not a re-implementation.

`render.yaml` deploys it as a single free Render web service with no settings to fill in and no API key. It loads a prebuilt index from `data/index/` (3.4 MB) instead of parsing the 51 MB of PDFs at boot, because a free instance is 0.1 CPU and 512 MB. `scripts/verify_demo.py` checks that the demo answers all 30 labelled questions exactly like the eval run below: same ranking, same sentences, same aggregate numbers.

Run it locally:

```bash
pip install -r requirements-web.txt
PYTHONPATH=src uvicorn raglab.demo:app --app-dir src --port 8000
# http://localhost:8000
```

## What is in the corpus

25 official NIST Special Publications from [nvlpubs.nist.gov](https://nvlpubs.nist.gov/), 2712 pages, about 970,000 words. They are all cybersecurity guidance, which makes retrieval hard in a useful way: they cite each other constantly, so the same strings ("SP 800-53", "SP 800-160 Volume 1") appear in a dozen documents.

The PDFs are committed in `data/docs/`. `data/sources.csv` lists every document with its source URL. `scripts/fetch_corpus.py` re-downloads anything missing from those URLs.

| Document | Title | Pages | Words |
|---|---|---|---|
| [800-115](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-115.pdf) | Technical Guide to Information Security Testing and Assessment | 80 | 33,788 |
| [800-122](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-122.pdf) | Guide to Protecting the Confidentiality of Personally Identifiable Information (PII) | 59 | 23,711 |
| [800-123](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-123.pdf) | Guide to General Server Security | 53 | 19,342 |
| [800-124r2](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-124r2.pdf) | Guidelines for Managing the Security of Mobile Devices in the Enterprise | 61 | 22,970 |
| [800-137](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-137.pdf) | Information Security Continuous Monitoring (ISCM) for Federal Information Systems and Organizations | 80 | 28,968 |
| [800-144](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-144.pdf) | Guidelines on Security and Privacy in Public Cloud Computing | 80 | 30,996 |
| [800-150](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-150.pdf) | Guide to Cyber Threat Information Sharing | 43 | 16,335 |
| [800-160v1r1](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-160v1r1.pdf) | Engineering Trustworthy Secure Systems | 195 | 68,492 |
| [800-171r3](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-171r3.pdf) | Protecting Controlled Unclassified Information in Nonfederal Systems and Organizations | 120 | 32,115 |
| [800-190](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-190.pdf) | Application Container Security Guide | 63 | 21,018 |
| [800-204](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-204.pdf) | Security Strategies for Microservices-based Application Systems | 50 | 16,533 |
| [800-207](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf) | Zero Trust Architecture | 59 | 21,311 |
| [800-209](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-209.pdf) | Security Guidelines for Storage Infrastructure | 79 | 28,961 |
| [800-218](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-218.pdf) | Secure Software Development Framework (SSDF) Version 1.1 | 36 | 13,767 |
| [800-30r1](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-30r1.pdf) | Guide for Conducting Risk Assessments | 95 | 41,508 |
| [800-37r2](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-37r2.pdf) | Risk Management Framework for Information Systems and Organizations | 183 | 71,914 |
| [800-40r4](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-40r4.pdf) | Guide to Enterprise Patch Management Planning: Preventive Maintenance for Technology | 28 | 9,674 |
| [800-52r2](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-52r2.pdf) | Guidelines for the Selection Configuration and Use of Transport Layer Security (TLS) Implementations | 72 | 24,660 |
| [800-53r5](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf) | Security and Privacy Controls for Information Systems and Organizations | 492 | 185,554 |
| [800-57pt1r5](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-57pt1r5.pdf) | Recommendation for Key Management: Part 1 - General | 171 | 67,872 |
| [800-61r3](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf) | Incident Response Recommendations and Considerations for Cybersecurity Risk Management | 48 | 13,270 |
| [800-63b-4](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b-4.pdf) | Digital Identity Guidelines: Authentication and Lifecycle Management | 129 | 41,224 |
| [800-82r3](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-82r3.pdf) | Guide to Operational Technology (OT) Security | 316 | 95,037 |
| [800-88r2](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-88r2.pdf) | Guidelines for Media Sanitization | 48 | 14,944 |
| [800-92](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-92.pdf) | Guide to Computer Security Log Management | 72 | 26,667 |
| **total** | 25 documents | **2712** | **970,631** |

## How it works

Five stages, one module each under `src/raglab/`.

1. `ingest.py` pulls text out of each PDF page with pypdf. It removes page numbers, joins words broken across lines, and drops any line that repeats on 40% or more of a document's pages, which is how running headers and footers go away. Every page keeps its number.
2. `chunk.py` turns a document into overlapping word windows, 180 words with 40 words of overlap by default. A chunk never crosses a document boundary, and each chunk remembers the page it starts on and the page it ends on.
3. `index.py` holds three retrievers over the same chunks. BM25 is written by hand on an inverted index, so there is no search library to install. The dense retriever embeds chunks with `all-MiniLM-L6-v2` and does cosine similarity. The hybrid retriever fuses the two ranked lists with reciprocal rank fusion.
4. `answer.py` has two backends. The extractive backend, which is the default, copies the sentences from the retrieved chunks that overlap the question most and keeps their citations. The `llm` backend sends the same chunks to any OpenAI-compatible chat endpoint.
5. `evaluate.py` scores each answer: hit-rate at k (did a chunk from the gold document show up), faithfulness, key-fact recall and token F1.

Faithfulness is the interesting one. Each sentence of the answer is checked against every sentence of the context the answerer was given, and it counts as supported when at least 60% of its content words appear in one context sentence. That is a word-overlap proxy for entailment. It is not a judge model, and the results below show why that matters.

## Setup and run

Needs Python 3.9 or newer. BM25 and the whole eval run on CPU in about a minute.

```bash
git clone <your-repo-url> rag-answer-quality-lab
cd rag-answer-quality-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# extract text, then answer one question
PYTHONPATH=src python -m raglab.cli ingest
PYTHONPATH=src python -m raglab.cli ask "how many phases does penetration testing have" --retriever bm25

# run the labelled question set
PYTHONPATH=src python -m raglab.cli eval --retriever bm25 --k 5

# print the markdown tables straight from the result files
PYTHONPATH=src python -m raglab.cli report
```

The extractive answerer returns up to three sentences, so a demo answer usually carries one or two sentences of preamble around the line that answers the question. That padding is not cosmetic: it is most of what the key-fact and token F1 numbers below are measuring.

The dense and hybrid retrievers need the optional install:

```bash
pip install -r requirements-dense.txt
PYTHONPATH=src python -m raglab.cli eval --retriever hybrid --k 5
```

The first dense run embeds all 6939 chunks and takes about 6 minutes on one CPU core. After that the vectors are cached in `cache/` and each run takes seconds. `scripts/run_all.sh` runs the five configurations used below.

The LLM backend is wired up but not measured here, because I did not have a key or a local model when I ran this. To try it:

```bash
export RAGLAB_LLM_BASE_URL=http://localhost:11434/v1
export RAGLAB_LLM_MODEL=llama3.2:3b
export RAGLAB_LLM_API_KEY=not-needed
PYTHONPATH=src python -m raglab.cli eval --answerer llm --retriever hybrid
```

## Results

30 labelled questions, one gold document each, all 25 documents covered at least once. Five runs.

| Run | Chunks | hit@1 | hit@3 | hit@5 | hit@10 | MRR | Faithfulness | Mean support | Key-fact recall | Token F1 | Calibration | Empty answers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25, 180w/40o, k=5 | 6939 | 0.767 | 0.867 | 0.867 | 0.867 | 0.811 | 0.95 | 0.955 | 0.744 | 0.099 | 0.022 | 0 |
| bm25, 400w/80o, k=5 | 3039 | 0.8 | 0.867 | 0.867 | 0.867 | 0.833 | 0.933 | 0.943 | 0.778 | 0.09 | 0.05 | 0 |
| bm25, 120w/30o, k=5 | 10789 | 0.767 | 0.833 | 0.833 | 0.833 | 0.794 | 0.933 | 0.947 | 0.767 | 0.093 | 0.011 | 0 |
| dense, 180w/40o, k=5 | 6939 | 0.767 | 0.9 | 0.933 | 0.933 | 0.831 | 0.983 | 0.964 | 0.411 | 0.063 | 0.05 | 0 |
| hybrid, 180w/40o, k=5 | 6939 | 0.833 | 0.933 | 0.933 | 0.933 | 0.872 | 0.967 | 0.957 | 0.711 | 0.095 | 0.039 | 0 |


Reading the columns: `hit@k` is the share of questions where a chunk from the gold document appeared in the top k retrieved chunks. `MRR` is the mean reciprocal rank of the first chunk from the gold document. `Faithfulness` is the share of answer sentences backed by the context the answerer saw. `Key-fact recall` is the share of the must-have strings (a number, a name) that made it into the answer. `Calibration` is the faithfulness score when each answer is deliberately scored against the next question's context, which is what an unfaithful answer looks like to the scorer.

Per-question retrieval rank. `miss` means the gold document was not retrieved at all in the top 10.

| # | Question | Gold doc | rank (bm25 180w) | rank (bm25 400w) | rank (bm25 120w) | rank (dense 180w) | rank (hybrid 180w) |
|---|---|---|---|---|---|---|---|
| q01 | How long must a password be if it is the only authentication factor, according to SP 800-63B-4? | 800-63b-4 | 3 | 1 | 1 | 4 | 3 |
| q02 | What maximum password length should verifiers permit, per SP 800-63B-4? | 800-63b-4 | 1 | 1 | 1 | 1 | 1 |
| q03 | What mechanism must a verifier implement to limit consecutive failed authentication attempts? | 800-63b-4 | 1 | 1 | 1 | 1 | 1 |
| q04 | How many steps does the Risk Management Framework have, and how are they divided? | 800-37r2 | 1 | 1 | 1 | 3 | 1 |
| q05 | How many steps make up the risk assessment process? | 800-30r1 | 1 | 1 | 1 | 1 | 1 |
| q06 | How many control families are in SP 800-53 Rev 5? | 800-53r5 | miss | miss | miss | 1 | 1 |
| q07 | How many phases does penetration testing have, per SP 800-115? | 800-115 | 1 | 1 | 2 | 1 | 1 |
| q08 | What are the three tiers of the ISCM approach in SP 800-137? | 800-137 | 1 | 1 | 1 | 1 | 1 |
| q09 | How many Functions does the Cybersecurity Framework have, and how many matter for incident response? | 800-61r3 | 1 | 1 | 1 | 1 | 1 |
| q10 | Below what security strength are hash functions no longer approved for protecting federal information? | 800-57pt1r5 | 1 | 1 | 1 | 2 | 1 |
| q11 | By what date did federal agencies have to support TLS 1.3? | 800-52r2 | 1 | 1 | 1 | 1 | 1 |
| q12 | What term does SP 800-123 use for a host with strong security controls and the least functionality possible? | 800-123 | 2 | 2 | 1 | 3 | 3 |
| q13 | What is least privilege, as SP 800-123 defines it? | 800-123 | miss | miss | miss | miss | miss |
| q14 | Which three cloud service delivery models does SP 800-144 describe? | 800-144 | 1 | 1 | 1 | 1 | 1 |
| q15 | Which step did SP 800-37 Rev 2 add to the Risk Management Framework? | 800-37r2 | miss | miss | miss | 1 | 2 |
| q16 | What are the four practice groups in the SSDF, SP 800-218? | 800-218 | 1 | 1 | 1 | 1 | 1 |
| q17 | What should be deployed to prevent, detect and respond to threats aimed at containers at runtime? | 800-190 | 1 | 1 | 1 | 1 | 1 |
| q18 | Which sanitization method rewrites or resets the storage media to a factory state? | 800-88r2 | 1 | 1 | 1 | 1 | 1 |
| q19 | Which sanitization method makes recovery infeasible with state-of-the-art laboratory techniques but keeps the media reusable? | 800-88r2 | 1 | 1 | 1 | 1 | 1 |
| q20 | What do microservices use to convey authorization decisions between services? | 800-204 | 1 | 1 | 1 | 1 | 1 |
| q21 | What two things can a user do to a mobile device that bypass built-in restrictions on security and OS use? | 800-124r2 | 1 | 1 | 1 | 2 | 1 |
| q22 | How should an organization prioritize its log management requirements? | 800-92 | 1 | 1 | 1 | 1 | 1 |
| q23 | Which sections of SP 800-209 give the security recommendations and guidelines for storage deployments? | 800-209 | 1 | 1 | 1 | 1 | 1 |
| q24 | What does SP 800-82 Rev 3 give guidance on securing? | 800-82r3 | 1 | 1 | 1 | 1 | 1 |
| q25 | What do organizations gain by exchanging cyber threat information within a sharing community? | 800-150 | 1 | 1 | 1 | 1 | 1 |
| q26 | What reduces the likelihood of harm from a breach involving PII? | 800-122 | 1 | 1 | 1 | 1 | 1 |
| q27 | What does enterprise patch management involve, per SP 800-40 Rev 4? | 800-40r4 | 1 | 1 | miss | 1 | 1 |
| q28 | What is SP 800-160 Volume 1 Revision 1 about? | 800-160v1r1 | miss | miss | miss | miss | miss |
| q29 | What kind of information does SP 800-171 Rev 3 protect on nonfederal systems? | 800-171r3 | 2 | 2 | 3 | 1 | 1 |
| q30 | How many of the SP 800-53 control families line up with the FIPS 200 minimum security requirements? | 800-53r5 | 1 | 1 | 1 | 1 | 1 |

The answers themselves for the hybrid run, trimmed to keep the table readable. Full untrimmed answers are in `eval/results/hybrid_180w-40o_k5.json`.

| # | Answer (trimmed) | Cited pages | Faithfulness | Key facts found |
|---|---|---|---|---|
| q01 | However, organizations may choose to establish certain rules for password generation (e.g., minimum character length for long passwords) under certain circumstances and can enforce this requirement in IA-5(1)(h). Mult ... | 800-53r5 p.166, 800-63b-4 p.35, 800-63b-4 p.35 | 1.0 | 0/1 |
| q02 | Verifiers and CSPs SHOULD permit a maximum password length of at least 64 characters. Verifiers SHOULD permit claimants to use the “paste” function when entering a password to facilitate password manager use when pass ... | 800-63b-4 p.25, 800-63b-4 p.26, 800-63b-4 p.27 | 1.0 | 1/1 |
| q03 | If the authentication secret is less than 64 bits long, the verifier SHALL implement a rate-limiting mechanism that effectively limits the total number of consecutive failed authentication attempts that can be made on ... | 800-63b-4 p.33, 800-63b-4 p.41, 800-63b-4 p.37 | 1.0 | 1/1 |
| q04 | 2.2 RISK MANAGEMENT FRAMEWORK STEPS AND STRUCTURE There are seven steps in the RMF; a preparatory step to ensure that organizations are ready to execute the process and six main steps. The steps are: • Prepare to exec ... | 800-37r2 p.27, 800-37r2 p.27, 800-30r1 p.28 | 1.0 | 2/2 |
| q05 | Figure 5 illustrates the basic steps in the risk assessment process and highlights the specific tasks for conducting the assessment. Figure 1 illustrates the four steps in the risk management process—including the ris ... | 800-30r1 p.32, 800-30r1 p.13, 800-30r1 p.33 | 1.0 | 1/1 |
| q06 | The 25 Of the 20 control families in NIST SP 800-53, 17 are aligned with the minimum security requirements in [FIPS 200]. 5 [SP800-53r5] control families. While many of the controls in NIST SP 800-53, Rev. | 800-53r5 p.35, 800-82r3 p.61, 800-82r3 p.21 | 1.0 | 1/1 |
| q07 | There are many acceptable ways of grouping the actions involved in performing penetration testing. 18 This is an example of how the penetration process can be divided into phases. 5.2.1 Penetration Testing Phases Figu ... | 800-115 p.36, 800-115 p.36, 800-115 p.36 | 1.0 | 1/1 |
| q08 | The concepts presented in NIST SP 800-39 and NIST SP 800-37 are expanded upon in order to provide guidelines sufficient for developing an ISCM strategy and implementing an ISCM program. The tiered approach herein mirr ... | 800-137 p.10, 800-137 p.10, 800-137 p.10 | 1.0 | 3/3 |
| q09 | Regardless of the incident response life cycle framework or model used, every organization should take incident response into consideration throughout their cybersecurity risk management Many individuals, teams, and t ... | 800-61r3 p.9, 800-61r3 p.9, 800-61r3 p.9 | 0.5 | 0/1 |
| q10 | for the FFC, IFC, and ECC algorithms may also be calculated using a formula in IG 7.5.69 Also, note that algorithm/key-size combinations that have been estimated at a maximum security strength of less than 112 bits (i ... | 800-57pt1r5 p.68, 800-57pt1r5 p.69, 800-57pt1r5 p.9 | 1.0 | 1/1 |
| q11 | Agencies shall support TLS 1.3 by January 1, 2024. 4.1 Protocol Version Support The client shall be configured to use TLS 1.2 and should be configured to use TLS 1.3. After this date, servers shall support TLS 1.3 for ... | 800-52r2 p.42, 800-52r2 p.42, 800-52r2 p.17 | 1.0 | 1/1 |
| q12 | Organizations that cannot use a container-specific OS should follow the guidance in NIST SP 800-123, Guide to General Server Security [23] to reduce the attack surface of their hosts as much as possible. that provides ... | 800-190 p.38, 800-53r5 p.425, 800-123 p.26 | 1.0 | 1/1 |
| q13 | PRIVILEGE Control: Employ the principle of least privilege, allowing only authorized accesses for users (or processes acting on behalf of users) that are necessary to accomplish assigned organizational tasks. Discussi ... | 800-53r5 p.63, 800-53r5 p.63, 800-171r3 p.20 | 1.0 | 0/1 |
| q14 | 2.2 Service Models Just as deployment models play an important role in cloud computing, service models are also an important consideration. A service model can be actualized as a public cloud or as any of the other de ... | 800-144 p.14, 800-144 p.14, 800-144 p.14 | 1.0 | 1/3 |
| q15 | 2, Risk Management Framework for Information Systems and Organizations: A System Life Cycle Approach for Security and Privacy [SP800-37r2], provides guidelines for applying the Risk Management Framework to federal inf ... | 800-82r3 p.61, 800-37r2 p.1, 800-37r2 p.1 | 1.0 | 0/1 |
| q16 | Provision (SP): Risk Management (RSK), Software Development (DEV), Systems Requirements Planning (SRP), Test and Evaluation (TST), Systems Development (SYS) • Operate and Maintain (OM): Systems Analysis (ANA) • Overse ... | 800-218 p.6, 800-218 p.12, 800-218 p.12 | 1.0 | 0/4 |
| q17 | Deploy and use a dedicated container security solution capable of preventing, detecting, and responding to threats aimed at containers during runtime. 4.4.4 App vulnerabilities Existing host-based intrusion detection  ... | 800-190 p.8, 800-190 p.37, 800-190 p.37 | 1.0 | 1/1 |
| q18 | Clear sanitization techniques can vary contextually for ISM other than dedicated storage devices, where the ISM (e.g., a basic cell phone, a piece of office equipment) only provides the ability to return the ISM to it ... | 800-88r2 p.18, 800-88r2 p.17, 800-88r2 p.42 | 1.0 | 1/1 |
| q19 | laboratory techniques. data A representation of information, including digital and non-digital formats, from which understandable information is derived. degauss To reduce the magnetic flux to virtual zero by applying ... | 800-88r2 p.41, 800-88r2 p.42, 800-88r2 p.42 | 1.0 | 1/1 |
| q20 | For authorization, a centralized architecture for provisioning and enforcement of access policies governing access to all microservices is required due to the sheer number of services, the implementation of services u ... | 800-204 p.25, 800-204 p.25, 800-204 p.25 | 1.0 | 1/1 |
| q21 | of firmware to initialize the device and load the mobile OS into memory, which includes the bootloader. for mobile device security include: • Manage wireless network interfaces (e.g., WiFi, Bluetooth, NFC). • Restrict ... | 800-124r2 p.16, 800-124r2 p.29, 800-124r2 p.21 | 1.0 | 2/2 |
| q22 | The following four measures give a brief explanation of these solutions: Prioritize log management appropriately throughout the organization. The organization can then prioritize its goals based on balancing the organ ... | 800-92 p.22, 800-92 p.22, 800-92 p.8 | 1.0 | 1/1 |
| q23 | 1, Guidelines for Media Sanitization (2014). • SP 800-125A, Revision 1, Security Recommendations for Server-based Hypervisor Platforms (2018). • SP 800-125B, Secure Virtual Network Configuration for Virtual Machine (V ... | 800-209 p.13, 800-82r3 p.126, 800-209 p.37 | 1.0 | 1/1 |
| q24 | is an abbreviated list of additional 800 series documents that are broadly applicable to the OT security community: • NIST SP 800-30, Rev. 2] The third version, SP 800-40, Revision 3, Guide to Enterprise Patch Managem ... | 800-82r3 p.209, 800-40r4 p.8, 800-190 p.56 | 1.0 | 0/1 |
| q25 | By developing and sharing threat information, organizations gain Additionally, sharing of cyber threat information allows organizations to better detect campaigns that target particular industry sectors, business enti ... | 800-150 p.11, 800-150 p.5, 800-150 p.5 | 1.0 | 1/1 |
| q26 | The types of harm that could be caused by a breach involving PII at the moderate impact level include financial loss due to identity theft or denial of benefits, public humiliation, discrimination, and the potential f ... | 800-122 p.18, 800-122 p.18, 800-122 p.31 | 1.0 | 0/1 |
| q27 | 2] The third version, SP 800-40, Revision 3, Guide to Enterprise Patch Management Technologies (2013), was written under the assumption that readers already understood the basics of patch management and that what they ... | 800-40r4 p.8, 800-40r4 p.8, 800-82r3 p.141 | 1.0 | 0/2 |
| q28 | H.2 Revision 1 The first revision of SP 800-52 was published in April 2014 [55]. Standards and Technology Special Publication 800-59, Guideline for Identifying an Information System as a National Security System, Augu ... | 800-52r2 p.72, 800-37r2 p.106, 800-37r2 p.107 | 1.0 | 1/1 |
| q29 | SP 800-171 security requirements represent a subset of the controls that are necessary to protect the 3 Operational Technology Overlay (“NIST SP 800-82 Rev 3 OT Overlay”). (National Institute of Standards and Technolo ... | 800-171r3 p.13, 800-82r3 p.230, 800-53r5 p.415 | 0.5 | 1/1 |
| q30 | The 25 Of the 20 control families in NIST SP 800-53, 17 are aligned with the minimum security requirements in [FIPS 200]. Publication Title FIPS 199 Standards for Security Categorization of Federal Information and Inf ... | 800-53r5 p.35, 800-144 p.10, 800-37r2 p.105 | 1.0 | 1/1 |

## What failed and why

This is the part I would want to read if someone else wrote it.

**Four questions fail in every BM25 configuration.** q06 (how many control families in SP 800-53), q13 (the definition of least privilege in SP 800-123), q15 (the Prepare step in SP 800-37), q28 (what SP 800-160 Volume 1 is about). All four fail because of vocabulary collision between documents that cite each other.

- q06: the query says "SP 800-53 Rev 5", so BM25 matched a chunk in SP 800-82 Rev 3 that lists SP 800-53 in a table. The real sentence, "Of the 20 control families in NIST SP 800-53, 17 are aligned with the minimum security requirements in FIPS 200", is on page 35 of a 492-page document that chunks into 2,400 windows. In the BM25 run the answerer never saw that page and returned a table-of-contents line instead: "5 [SP800-53r5] control families. 5 security controls". In the hybrid run it did reach the right page, but two junk sentences from SP 800-82 came along with the good one. Faithfulness scored both of those answers 1.0.
- q13: the definition of least privilege in SP 800-123 lost to chunks from SP 800-171, SP 800-53 and SP 800-82 that also contain the words "least privilege". The answer came back as a run of control-family headings.
- q15: retrieval found SP 800-82 Rev 3, which quotes SP 800-37's Prepare step in a table. The answer looked right and the key fact "prepare" was found, but the citation points at the wrong document. Two metrics disagree on the same row: hit-rate calls it a miss, key-fact recall calls it a win.
- q28: "SP 800-160 Volume 1 Revision 1" appears in the reference list of SP 800-37, and the reference list won over the document itself.

**Dense retrieval got better hit-rate and much worse answers.** Dense hit@5 is 0.933 against BM25's 0.867, and dense MRR is higher too. Key-fact recall fell from 0.744 to 0.411. The reason is visible in the rows: dense finds the right document but a neighbouring chunk, and the extractive answerer then copies a sentence that shares vocabulary with the question and not the sentence that holds the number. Retrieval metrics and answer quality moved in opposite directions.

**Faithfulness cannot go down with this answerer.** It sits between 0.93 and 0.98 for every run because the extractive backend copies sentences out of the context it was handed. By construction, almost every answer sentence is a context sentence. The calibration column is the sanity check: score each answer against the next question's context and faithfulness drops to 0.011 to 0.05. So the scorer does detect unsupported text, the pipeline just cannot produce any. On a real generative model this column would be the only one worth reading. Here it mostly measures the answerer's copying.

**Token F1 is not telling us anything.** 0.063 to 0.099 across all runs. My gold answers are one short sentence, the extractive answers are two or three copied sentences, and F1 punishes the length difference. I kept the column because I measured it, not because it means much.

**Chunk size moved hit@1 and nothing else.** 400-word chunks gave hit@1 of 0.8 against 0.767 for 180 words, and 120-word chunks dropped a question (q27, patch management). hit@5 stayed at 0.867 or 0.833 and the same four documents stayed missing. Bigger chunks help the rank of the right document; they do not fix vocabulary mismatch.

**The cleaning step is a guess I did not check.** Dropping every line that appears on 40% of a document's pages removes headers and footers, and probably removes some repeated table headings that mattered. 27 pages across the corpus came out with almost no text, mostly cover pages and the withdrawn-publication notice page that NIST puts in front of older revisions. Those pages are silently gone from the index and nothing in the results tells you so.

**What I would do next, in order.** Put a small cross-encoder reranker on the top 20 dense hits, since dense already finds the right document and the failure is at the chunk level. Replace the extractive backend with a 3B local model so the faithfulness number means something. Add a second gold document to the four questions above, because "SP 800-37's Prepare step" is genuinely answered by SP 800-82 quoting it, and my single-document label is too strict for those rows.

## Repo layout

```
data/docs/            25 NIST PDFs, committed
data/sources.csv      doc_id, title, url, file
data/index/           prebuilt chunks and BM25 index that the demo loads
eval/questions.jsonl  30 labelled questions with gold doc and must-have facts
eval/results/         one JSON per run, every per-question row included
web/index.html        the demo page, one file, no build step
render.yaml           one free Render web service, no manual settings
scripts/fetch_corpus.py   re-download the PDFs from sources.csv
scripts/run_all.sh        run the five configurations
scripts/build_web_index.py  build data/index/ from the PDFs
scripts/verify_demo.py      check the demo reproduces the eval run
src/raglab/           ingest, chunk, index, answer, evaluate, compiled_index, demo, cli
cache/                extracted text, chunks and embeddings (gitignored)
```
