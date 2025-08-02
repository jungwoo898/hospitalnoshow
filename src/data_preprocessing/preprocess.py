# -*- coding: utf-8 -*-
"""
병원 노쇼 환자 데이터 전처리 모듈

이 모듈은 병원 노쇼 환자 데이터의 전처리를 담당합니다.
주요 기능:
- 데이터 로드 및 기본 정보 확인
- 결측치 처리
- 이상치 제거
- 데이터 타입 변환
- 파생 변수 생성
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class MedicalDataPreprocessor:
    """병원 노쇼 환자 데이터 전처리 클래스"""
    
    def __init__(self, data_path='../data/medical.csv'):
        """
        초기화
        
        Args:
            data_path (str): 데이터 파일 경로
        """
        self.data_path = data_path
        self.df = None
        self.processed_df = None
        
    def load_data(self):
        """데이터 로드 및 기본 정보 확인"""
        print("=== 데이터 로드 및 확인 ===")
        self.df = pd.read_csv(self.data_path)
        
        print(f"데이터 크기: {self.df.shape}")
        print("\n데이터 정보:")
        print(self.df.info())
        
        print("\n기본 통계량:")
        print(self.df.describe())
        
        return self.df
    
    def check_missing_values(self):
        """결측치 확인"""
        print("\n=== 결측치 확인 ===")
        missing_info = self.df.isnull().sum()
        print("결측치 개수:")
        print(missing_info[missing_info > 0])
        
        # 결측치가 있는 행 확인
        rows_with_missing = self.df.isnull().any(axis=1)
        print(f"\n결측치가 있는 행 수: {rows_with_missing.sum()}")
        
        return missing_info
    
    def remove_outliers(self):
        """이상치 제거"""
        print("\n=== 이상치 제거 ===")
        
        # 나이 이상치 제거
        print("나이 분포 확인:")
        plt.figure(figsize=(16, 2))
        sns.boxplot(x=self.df.Age)
        plt.title('나이 분포 (이상치 제거 전)')
        plt.show()
        
        # 나이 110세 이하로 제한
        self.df = self.df[self.df.Age <= 110]
        print(f"나이 이상치 제거 후 데이터 크기: {self.df.shape}")
        
        # 나이 0세 이상으로 제한
        self.df = self.df[self.df.Age >= 0]
        print(f"나이 0세 이상 제한 후 데이터 크기: {self.df.shape}")
        
        plt.figure(figsize=(16, 2))
        sns.boxplot(x=self.df.Age)
        plt.title('나이 분포 (이상치 제거 후)')
        plt.show()
        
        return self.df
    
    def convert_data_types(self):
        """데이터 타입 변환"""
        print("\n=== 데이터 타입 변환 ===")
        
        # No-show 컬럼을 수치형으로 변환
        self.df['No-show'] = self.df['No-show'].map({'Yes': 1, 'No': 0})
        print("No-show 컬럼 변환 완료")
        print("No-show 값 분포:")
        print(self.df['No-show'].value_counts())
        
        # 날짜 컬럼을 datetime으로 변환
        self.df['AppointmentDay'] = pd.to_datetime(self.df['AppointmentDay'])
        self.df['ScheduledDay'] = pd.to_datetime(self.df['ScheduledDay'])
        print("날짜 컬럼 변환 완료")
        
        print("\n변환 후 데이터 정보:")
        print(self.df.info())
        
        return self.df
    
    def create_derived_features(self):
        """파생 변수 생성"""
        print("\n=== 파생 변수 생성 ===")
        
        # 대기 기간 계산
        self.df['waiting_day'] = (self.df['AppointmentDay'].dt.dayofyear - 
                                 self.df['ScheduledDay'].dt.dayofyear)
        
        # 대기 기간 이상치 제거 (음수 값)
        self.df = self.df[self.df.waiting_day >= 0]
        print(f"대기 기간 이상치 제거 후 데이터 크기: {self.df.shape}")
        
        # 요일 정보 추가
        self.df['appointment_dayofweek'] = self.df['AppointmentDay'].dt.dayofweek
        self.df['scheduled_dayofweek'] = self.df['ScheduledDay'].dt.dayofweek
        
        # 월 정보 추가
        self.df['appointment_month'] = self.df['AppointmentDay'].dt.month
        self.df['scheduled_month'] = self.df['ScheduledDay'].dt.month
        
        print("파생 변수 생성 완료:")
        print("- waiting_day: 대기 기간")
        print("- appointment_dayofweek: 예약일 요일")
        print("- scheduled_dayofweek: 예약한 날의 요일")
        print("- appointment_month: 예약일 월")
        print("- scheduled_month: 예약한 날의 월")
        
        return self.df
    
    def analyze_waiting_patterns(self):
        """대기 기간 패턴 분석"""
        print("\n=== 대기 기간 패턴 분석 ===")
        
        # 당일 예약 환자 분석
        same_day = self.df[self.df.waiting_day == 0]
        print(f"당일 예약 환자 수: {len(same_day)}")
        print(f"당일 예약 노쇼율: {same_day['No-show'].mean():.3f}")
        
        # 대기 기간별 노쇼율
        waiting_stats = self.df.groupby('waiting_day')['No-show'].agg(['count', 'mean'])
        print("\n대기 기간별 노쇼율:")
        print(waiting_stats.head(10))
        
        return waiting_stats
    
    def save_processed_data(self, output_path='../data/processed_medical.csv'):
        """전처리된 데이터 저장"""
        print(f"\n=== 전처리된 데이터 저장 ===")
        self.processed_df = self.df.copy()
        self.processed_df.to_csv(output_path, index=False)
        print(f"데이터가 {output_path}에 저장되었습니다.")
        
        return self.processed_df
    
    def run_full_preprocessing(self):
        """전체 전처리 과정 실행"""
        print("🏥 병원 노쇼 환자 데이터 전처리 시작")
        print("=" * 50)
        
        # 1. 데이터 로드
        self.load_data()
        
        # 2. 결측치 확인
        self.check_missing_values()
        
        # 3. 이상치 제거
        self.remove_outliers()
        
        # 4. 데이터 타입 변환
        self.convert_data_types()
        
        # 5. 파생 변수 생성
        self.create_derived_features()
        
        # 6. 대기 기간 패턴 분석
        self.analyze_waiting_patterns()
        
        # 7. 전처리된 데이터 저장
        self.save_processed_data()
        
        print("\n✅ 전처리 완료!")
        print(f"최종 데이터 크기: {self.df.shape}")
        
        return self.df

def main():
    """메인 실행 함수"""
    preprocessor = MedicalDataPreprocessor()
    processed_data = preprocessor.run_full_preprocessing()
    
    return processed_data

if __name__ == "__main__":
    main() 