# 🏥 병원 노쇼 환자 예측 및 데이터 분석 프로젝트

## 📋 프로젝트 개요

이 프로젝트는 병원 예약 시스템에서 발생하는 **노쇼(No-Show)** 문제를 해결하기 위한 종합적인 데이터 분석 프로젝트입니다. 

### 🎯 주요 목표
- 병원 노쇼 환자의 특징 파악
- 노쇼 발생률을 높이는 요인 분석
- 노쇼 예측 모델 개발
- 병원 운영 효율성 개선 방안 제시

## 📊 데이터셋 정보

### 주요 데이터셋
- **medical.csv**: 병원 노쇼 환자 데이터 (8.7MB)
- **apple_data.csv**: 애플 주식 시계열 데이터
- **play.csv**: 날씨 기반 활동 예측 데이터

## 🛠️ 기술 스택

- **Python**: 데이터 분석 및 머신러닝
- **Pandas**: 데이터 전처리 및 조작
- **NumPy**: 수치 계산
- **Matplotlib/Seaborn**: 데이터 시각화
- **Scikit-learn**: 머신러닝 모델링

## 📁 프로젝트 구조

```
20250221/
├── README.md                           # 프로젝트 설명서
├── requirements.txt                    # 의존성 패키지
├── data/                              # 데이터 파일
│   ├── medical.csv                    # 병원 노쇼 데이터
│   ├── medical.xls                    # 엑셀 형식 데이터
│   └── play.csv                       # 날씨 활동 데이터
├── src/                               # 소스 코드
│   ├── data_preprocessing/            # 데이터 전처리
│   ├── exploratory_analysis/          # 탐색적 데이터 분석
│   ├── modeling/                      # 머신러닝 모델링
│   └── visualization/                 # 시각화
├── notebooks/                         # Jupyter 노트북
├── results/                           # 분석 결과
└── docs/                             # 문서
```

## 🚀 시작하기

### 1. 환경 설정
```bash
# 저장소 클론
git clone [repository-url]
cd 20250221

# 가상환경 생성 (선택사항)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. 데이터 분석 실행
```bash
# 데이터 전처리
python src/data_preprocessing/preprocess.py

# 탐색적 데이터 분석
python src/exploratory_analysis/eda.py

# 모델링
python src/modeling/train_model.py
```

## 📈 주요 분석 내용

### 1. 데이터 전처리
- 결측치 처리 및 이상치 제거
- 데이터 타입 변환 및 표준화
- 파생 변수 생성 (대기 기간, 요일 등)

### 2. 탐색적 데이터 분석
- 노쇼율과 환자 특성 간의 관계 분석
- 시간대별, 요일별 노쇼 패턴 분석
- 연령, 성별, 진료 유형별 노쇼율 비교

### 3. 머신러닝 모델링
- 노쇼 예측 모델 개발
- 모델 성능 평가 및 최적화
- 중요 변수 분석

## 📊 주요 발견사항

1. **대기 기간과 노쇼율의 상관관계**
   - 당일 예약 환자의 노쇼율이 낮음
   - 대기 기간이 길수록 노쇼율 증가

2. **요일별 노쇼 패턴**
   - 월요일과 금요일의 노쇼율이 높음
   - 주말 예약의 노쇼율이 상대적으로 낮음

3. **환자 특성별 노쇼율**
   - 연령대별 노쇼율 차이
   - 성별에 따른 노쇼 패턴 차이

## 🤝 기여하기

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## 📞 문의

프로젝트에 대한 문의사항이 있으시면 이슈를 생성해 주세요.

---

**⭐ 이 프로젝트가 도움이 되었다면 스타를 눌러주세요!** 