# -*- coding: utf-8 -*-
"""
병원 노쇼 환자 예측 모델링

이 모듈은 병원 노쇼 환자 예측을 위한 머신러닝 모델을 개발합니다.
주요 기능:
- 특성 엔지니어링
- 모델 선택 및 훈련
- 모델 성능 평가
- 하이퍼파라미터 튜닝
- 모델 해석
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.feature_selection import SelectKBest, f_classif
import joblib
import warnings
warnings.filterwarnings('ignore')

class NoShowPredictor:
    """병원 노쇼 환자 예측 모델 클래스"""
    
    def __init__(self, data_path='../data/processed_medical.csv'):
        """
        초기화
        
        Args:
            data_path (str): 전처리된 데이터 파일 경로
        """
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.models = {}
        self.feature_importance = None
        
    def load_data(self):
        """데이터 로드"""
        print("=== 데이터 로드 ===")
        self.df = pd.read_csv(self.data_path)
        print(f"데이터 크기: {self.df.shape}")
        return self.df
    
    def feature_engineering(self):
        """특성 엔지니어링"""
        print("\n=== 특성 엔지니어링 ===")
        
        # 범주형 변수 인코딩
        categorical_cols = ['Gender', 'Neighbourhood']
        for col in categorical_cols:
            if col in self.df.columns:
                le = LabelEncoder()
                self.df[f'{col}_encoded'] = le.fit_transform(self.df[col])
                self.label_encoders[col] = le
        
        # 나이 구간 생성
        self.df['age_group'] = pd.cut(
            self.df['Age'], 
            bins=[0, 18, 30, 50, 70, 100], 
            labels=[0, 1, 2, 3, 4]
        ).astype(int)
        
        # 대기 시간 구간 생성
        self.df['waiting_category'] = pd.cut(
            self.df['waiting_day'], 
            bins=[0, 1, 7, 30, 1000], 
            labels=[0, 1, 2, 3]
        ).astype(int)
        
        # 요일 더미 변수 생성
        self.df['is_monday'] = (self.df['appointment_dayofweek'] == 0).astype(int)
        self.df['is_friday'] = (self.df['appointment_dayofweek'] == 4).astype(int)
        self.df['is_weekend'] = (self.df['appointment_dayofweek'] >= 5).astype(int)
        
        # 시간대별 변수 생성
        self.df['is_morning'] = (self.df['appointment_dayofweek'] < 12).astype(int)
        
        print("특성 엔지니어링 완료")
        return self.df
    
    def select_features(self):
        """특성 선택"""
        print("\n=== 특성 선택 ===")
        
        # 수치형 특성만 선택
        feature_cols = [
            'Age', 'waiting_day', 'appointment_dayofweek', 'scheduled_dayofweek',
            'appointment_month', 'scheduled_month', 'age_group', 'waiting_category',
            'is_monday', 'is_friday', 'is_weekend', 'is_morning'
        ]
        
        # 범주형 변수 추가
        for col in ['Gender', 'Neighbourhood']:
            if f'{col}_encoded' in self.df.columns:
                feature_cols.append(f'{col}_encoded')
        
        # 특성 선택
        X = self.df[feature_cols].copy()
        y = self.df['No-show']
        
        # 결측치 처리
        X = X.fillna(X.mean())
        
        print(f"선택된 특성: {len(feature_cols)}개")
        print(f"특성 목록: {feature_cols}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """데이터 분할"""
        print("\n=== 데이터 분할 ===")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"훈련 데이터 크기: {self.X_train.shape}")
        print(f"테스트 데이터 크기: {self.X_test.shape}")
        print(f"훈련 데이터 노쇼율: {self.y_train.mean():.3f}")
        print(f"테스트 데이터 노쇼율: {self.y_test.mean():.3f}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def scale_features(self):
        """특성 스케일링"""
        print("\n=== 특성 스케일링 ===")
        
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("특성 스케일링 완료")
        
        return self.X_train_scaled, self.X_test_scaled
    
    def train_models(self):
        """모델 훈련"""
        print("\n=== 모델 훈련 ===")
        
        # 모델 정의
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
        }
        
        # 모델 훈련 및 평가
        results = {}
        
        for name, model in models.items():
            print(f"\n{name} 훈련 중...")
            
            # 교차 검증
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5, scoring='roc_auc')
            
            # 모델 훈련
            model.fit(self.X_train_scaled, self.y_train)
            
            # 예측
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # 성능 평가
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'cv_scores': cv_scores,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'roc_auc': roc_auc
            }
            
            print(f"{name} - CV ROC AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
            print(f"{name} - Test ROC AUC: {roc_auc:.3f}")
        
        self.models = results
        return results
    
    def evaluate_models(self):
        """모델 평가"""
        print("\n=== 모델 평가 ===")
        
        for name, result in self.models.items():
            print(f"\n{name} 평가 결과:")
            print("=" * 40)
            
            # 분류 리포트
            print("분류 리포트:")
            print(classification_report(self.y_test, result['y_pred']))
            
            # 혼동 행렬
            cm = confusion_matrix(self.y_test, result['y_pred'])
            print("혼동 행렬:")
            print(cm)
            
            # ROC 곡선
            fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'{name} (AUC = {result["roc_auc"]:.3f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'{name} ROC Curve')
            plt.legend()
            plt.grid(True)
            plt.show()
    
    def feature_importance_analysis(self):
        """특성 중요도 분석"""
        print("\n=== 특성 중요도 분석 ===")
        
        # Random Forest 모델의 특성 중요도
        rf_model = self.models['Random Forest']['model']
        feature_names = self.X_train.columns
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("특성 중요도 (상위 10개):")
        print(importance_df.head(10))
        
        # 특성 중요도 시각화
        plt.figure(figsize=(10, 6))
        top_features = importance_df.head(10)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('특성 중요도')
        plt.title('Random Forest 특성 중요도 (상위 10개)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        self.feature_importance = importance_df
        return importance_df
    
    def hyperparameter_tuning(self):
        """하이퍼파라미터 튜닝"""
        print("\n=== 하이퍼파라미터 튜닝 ===")
        
        # Random Forest 하이퍼파라미터 튜닝
        rf_param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf_grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42),
            rf_param_grid,
            cv=5,
            scoring='roc_auc',
            n_jobs=-1
        )
        
        print("Random Forest 하이퍼파라미터 튜닝 중...")
        rf_grid_search.fit(self.X_train_scaled, self.y_train)
        
        print(f"최적 파라미터: {rf_grid_search.best_params_}")
        print(f"최적 CV 점수: {rf_grid_search.best_score_:.3f}")
        
        # 최적 모델로 예측
        best_rf = rf_grid_search.best_estimator_
        y_pred_best = best_rf.predict(self.X_test_scaled)
        y_pred_proba_best = best_rf.predict_proba(self.X_test_scaled)[:, 1]
        
        best_roc_auc = roc_auc_score(self.y_test, y_pred_proba_best)
        print(f"최적 모델 테스트 ROC AUC: {best_roc_auc:.3f}")
        
        return best_rf, best_roc_auc
    
    def save_model(self, model, model_path='../results/best_model.pkl'):
        """모델 저장"""
        print(f"\n=== 모델 저장 ===")
        
        # 결과 디렉토리 생성
        import os
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # 모델 저장
        joblib.dump(model, model_path)
        print(f"모델이 {model_path}에 저장되었습니다.")
        
        # 특성 중요도 저장
        if self.feature_importance is not None:
            importance_path = model_path.replace('.pkl', '_importance.csv')
            self.feature_importance.to_csv(importance_path, index=False)
            print(f"특성 중요도가 {importance_path}에 저장되었습니다.")
    
    def generate_predictions(self, model, new_data_path=None):
        """새로운 데이터에 대한 예측"""
        print("\n=== 새로운 데이터 예측 ===")
        
        if new_data_path:
            # 새로운 데이터 로드 및 전처리
            new_data = pd.read_csv(new_data_path)
            # 여기에 전처리 로직 추가
        else:
            # 테스트 데이터로 예측
            predictions = model.predict(self.X_test_scaled)
            prediction_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # 예측 결과 저장
            results_df = pd.DataFrame({
                'actual': self.y_test,
                'predicted': predictions,
                'prediction_probability': prediction_proba
            })
            
            results_path = '../results/predictions.csv'
            results_df.to_csv(results_path, index=False)
            print(f"예측 결과가 {results_path}에 저장되었습니다.")
            
            return results_df
    
    def run_full_modeling(self):
        """전체 모델링 과정 실행"""
        print("🤖 병원 노쇼 환자 예측 모델링 시작")
        print("=" * 50)
        
        # 1. 데이터 로드
        self.load_data()
        
        # 2. 특성 엔지니어링
        self.feature_engineering()
        
        # 3. 특성 선택
        X, y = self.select_features()
        
        # 4. 데이터 분할
        self.split_data(X, y)
        
        # 5. 특성 스케일링
        self.scale_features()
        
        # 6. 모델 훈련
        self.train_models()
        
        # 7. 모델 평가
        self.evaluate_models()
        
        # 8. 특성 중요도 분석
        self.feature_importance_analysis()
        
        # 9. 하이퍼파라미터 튜닝
        best_model, best_score = self.hyperparameter_tuning()
        
        # 10. 모델 저장
        self.save_model(best_model)
        
        # 11. 예측 생성
        predictions = self.generate_predictions(best_model)
        
        print("\n✅ 모델링 완료!")
        print(f"최적 모델 ROC AUC: {best_score:.3f}")
        
        return best_model, predictions

def main():
    """메인 실행 함수"""
    predictor = NoShowPredictor()
    best_model, predictions = predictor.run_full_modeling()
    
    return best_model, predictions

if __name__ == "__main__":
    main() 