# -*- coding: utf-8 -*-
"""
병원 노쇼 환자 데이터 탐색적 데이터 분석 (EDA)

이 모듈은 병원 노쇼 환자 데이터의 탐색적 분석을 담당합니다.
주요 기능:
- 데이터 분포 분석
- 변수 간 상관관계 분석
- 시각화를 통한 패턴 발견
- 노쇼율에 영향을 미치는 요인 분석
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class MedicalDataExplorer:
    """병원 노쇼 환자 데이터 탐색적 분석 클래스"""
    
    def __init__(self, data_path='../data/processed_medical.csv'):
        """
        초기화
        
        Args:
            data_path (str): 전처리된 데이터 파일 경로
        """
        self.data_path = data_path
        self.df = None
        
    def load_data(self):
        """데이터 로드"""
        print("=== 데이터 로드 ===")
        self.df = pd.read_csv(self.data_path)
        print(f"데이터 크기: {self.df.shape}")
        return self.df
    
    def analyze_target_variable(self):
        """타겟 변수(No-show) 분석"""
        print("\n=== 타겟 변수 분석 ===")
        
        # 노쇼율 계산
        no_show_rate = self.df['No-show'].mean()
        print(f"전체 노쇼율: {no_show_rate:.3f} ({no_show_rate*100:.1f}%)")
        
        # 노쇼 분포 시각화
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        self.df['No-show'].value_counts().plot(kind='bar')
        plt.title('No-show 분포')
        plt.xlabel('No-show')
        plt.ylabel('개수')
        
        plt.subplot(1, 2, 2)
        self.df['No-show'].value_counts(normalize=True).plot(kind='pie', autopct='%1.1f%%')
        plt.title('No-show 비율')
        
        plt.tight_layout()
        plt.show()
        
        return no_show_rate
    
    def analyze_demographic_features(self):
        """인구통계학적 특성 분석"""
        print("\n=== 인구통계학적 특성 분석 ===")
        
        # 성별 분석
        gender_analysis = self.df.groupby('Gender')['No-show'].agg(['count', 'mean'])
        print("성별 노쇼율:")
        print(gender_analysis)
        
        # 나이 분석
        age_bins = [0, 18, 30, 50, 70, 100]
        age_labels = ['0-18', '19-30', '31-50', '51-70', '70+']
        self.df['age_group'] = pd.cut(self.df['Age'], bins=age_bins, labels=age_labels)
        
        age_analysis = self.df.groupby('age_group')['No-show'].agg(['count', 'mean'])
        print("\n연령대별 노쇼율:")
        print(age_analysis)
        
        # 시각화
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        gender_analysis['mean'].plot(kind='bar')
        plt.title('성별 노쇼율')
        plt.ylabel('노쇼율')
        
        plt.subplot(1, 3, 2)
        age_analysis['mean'].plot(kind='bar')
        plt.title('연령대별 노쇼율')
        plt.ylabel('노쇼율')
        
        plt.subplot(1, 3, 3)
        plt.hist(self.df['Age'], bins=20, alpha=0.7)
        plt.title('나이 분포')
        plt.xlabel('나이')
        plt.ylabel('빈도')
        
        plt.tight_layout()
        plt.show()
        
        return gender_analysis, age_analysis
    
    def analyze_temporal_features(self):
        """시간적 특성 분석"""
        print("\n=== 시간적 특성 분석 ===")
        
        # 요일별 분석
        day_names = ['월요일', '화요일', '수요일', '목요일', '금요일', '토요일', '일요일']
        self.df['appointment_day_name'] = self.df['appointment_dayofweek'].map(
            dict(zip(range(7), day_names))
        )
        
        day_analysis = self.df.groupby('appointment_day_name')['No-show'].agg(['count', 'mean'])
        print("요일별 노쇼율:")
        print(day_analysis)
        
        # 월별 분석
        month_analysis = self.df.groupby('appointment_month')['No-show'].agg(['count', 'mean'])
        print("\n월별 노쇼율:")
        print(month_analysis)
        
        # 대기 기간별 분석
        waiting_analysis = self.df.groupby('waiting_day')['No-show'].agg(['count', 'mean'])
        print("\n대기 기간별 노쇼율 (상위 10개):")
        print(waiting_analysis.head(10))
        
        # 시각화
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        day_analysis['mean'].plot(kind='bar')
        plt.title('요일별 노쇼율')
        plt.ylabel('노쇼율')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 3, 2)
        month_analysis['mean'].plot(kind='bar')
        plt.title('월별 노쇼율')
        plt.ylabel('노쇼율')
        
        plt.subplot(1, 3, 3)
        plt.scatter(waiting_analysis.index, waiting_analysis['mean'], alpha=0.6)
        plt.title('대기 기간별 노쇼율')
        plt.xlabel('대기 기간 (일)')
        plt.ylabel('노쇼율')
        
        plt.tight_layout()
        plt.show()
        
        return day_analysis, month_analysis, waiting_analysis
    
    def analyze_medical_features(self):
        """의료 관련 특성 분석"""
        print("\n=== 의료 관련 특성 분석 ===")
        
        # 진료 유형별 분석
        if 'AppointmentType' in self.df.columns:
            type_analysis = self.df.groupby('AppointmentType')['No-show'].agg(['count', 'mean'])
            print("진료 유형별 노쇼율:")
            print(type_analysis)
        
        # 질병별 분석
        if 'Disease' in self.df.columns:
            disease_analysis = self.df.groupby('Disease')['No-show'].agg(['count', 'mean'])
            print("\n질병별 노쇼율:")
            print(disease_analysis)
        
        # 시각화
        plt.figure(figsize=(12, 4))
        
        if 'AppointmentType' in self.df.columns:
            plt.subplot(1, 2, 1)
            type_analysis['mean'].plot(kind='bar')
            plt.title('진료 유형별 노쇼율')
            plt.ylabel('노쇼율')
            plt.xticks(rotation=45)
        
        if 'Disease' in self.df.columns:
            plt.subplot(1, 2, 2)
            disease_analysis['mean'].plot(kind='bar')
            plt.title('질병별 노쇼율')
            plt.ylabel('노쇼율')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def correlation_analysis(self):
        """상관관계 분석"""
        print("\n=== 상관관계 분석 ===")
        
        # 수치형 변수만 선택
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numeric_cols].corr()
        
        print("상관관계 행렬:")
        print(correlation_matrix['No-show'].sort_values(ascending=False))
        
        # 상관관계 히트맵
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('변수 간 상관관계')
        plt.show()
        
        return correlation_matrix
    
    def waiting_time_analysis(self):
        """대기 시간 심화 분석"""
        print("\n=== 대기 시간 심화 분석 ===")
        
        # 대기 시간 구간별 분석
        self.df['waiting_category'] = pd.cut(
            self.df['waiting_day'], 
            bins=[0, 1, 7, 30, 1000], 
            labels=['당일', '1-7일', '8-30일', '30일+']
        )
        
        waiting_cat_analysis = self.df.groupby('waiting_category')['No-show'].agg(['count', 'mean'])
        print("대기 시간 구간별 노쇼율:")
        print(waiting_cat_analysis)
        
        # 시각화
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        waiting_cat_analysis['mean'].plot(kind='bar')
        plt.title('대기 시간 구간별 노쇼율')
        plt.ylabel('노쇼율')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 2, 2)
        plt.scatter(self.df['waiting_day'], self.df['No-show'], alpha=0.1)
        plt.title('대기 시간 vs 노쇼')
        plt.xlabel('대기 시간 (일)')
        plt.ylabel('노쇼 (1=노쇼, 0=방문)')
        
        plt.tight_layout()
        plt.show()
        
        return waiting_cat_analysis
    
    def generate_insights(self):
        """주요 인사이트 생성"""
        print("\n=== 주요 인사이트 ===")
        
        insights = []
        
        # 1. 전체 노쇼율
        overall_rate = self.df['No-show'].mean()
        insights.append(f"전체 노쇼율: {overall_rate:.3f} ({overall_rate*100:.1f}%)")
        
        # 2. 대기 시간과 노쇼율의 관계
        same_day_rate = self.df[self.df['waiting_day'] == 0]['No-show'].mean()
        long_wait_rate = self.df[self.df['waiting_day'] > 7]['No-show'].mean()
        insights.append(f"당일 예약 노쇼율: {same_day_rate:.3f} vs 장기 대기 노쇼율: {long_wait_rate:.3f}")
        
        # 3. 요일별 패턴
        day_rates = self.df.groupby('appointment_dayofweek')['No-show'].mean()
        worst_day = day_rates.idxmax()
        best_day = day_rates.idxmin()
        day_names = ['월', '화', '수', '목', '금', '토', '일']
        insights.append(f"노쇼율이 가장 높은 요일: {day_names[worst_day]} ({day_rates[worst_day]:.3f})")
        insights.append(f"노쇼율이 가장 낮은 요일: {day_names[best_day]} ({day_rates[best_day]:.3f})")
        
        # 4. 연령대별 패턴
        age_rates = self.df.groupby('age_group')['No-show'].mean()
        worst_age = age_rates.idxmax()
        best_age = age_rates.idxmin()
        insights.append(f"노쇼율이 가장 높은 연령대: {worst_age} ({age_rates[worst_age]:.3f})")
        insights.append(f"노쇼율이 가장 낮은 연령대: {best_age} ({age_rates[best_age]:.3f})")
        
        for i, insight in enumerate(insights, 1):
            print(f"{i}. {insight}")
        
        return insights
    
    def run_full_eda(self):
        """전체 EDA 실행"""
        print("🔍 병원 노쇼 환자 데이터 탐색적 분석 시작")
        print("=" * 50)
        
        # 1. 데이터 로드
        self.load_data()
        
        # 2. 타겟 변수 분석
        self.analyze_target_variable()
        
        # 3. 인구통계학적 특성 분석
        self.analyze_demographic_features()
        
        # 4. 시간적 특성 분석
        self.analyze_temporal_features()
        
        # 5. 의료 관련 특성 분석
        self.analyze_medical_features()
        
        # 6. 상관관계 분석
        self.correlation_analysis()
        
        # 7. 대기 시간 심화 분석
        self.waiting_time_analysis()
        
        # 8. 주요 인사이트 생성
        insights = self.generate_insights()
        
        print("\n✅ 탐색적 데이터 분석 완료!")
        
        return self.df, insights

def main():
    """메인 실행 함수"""
    explorer = MedicalDataExplorer()
    data, insights = explorer.run_full_eda()
    
    return data, insights

if __name__ == "__main__":
    main() 