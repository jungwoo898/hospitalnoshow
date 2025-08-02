# -*- coding: utf-8 -*-
"""
Created on Fri Feb 21 09:05:38 2025

@author: Admin
### 병원 노쇼 환자 데이터 분석 ###

문제 정의:
- 병원에서는 예약한 환자들이 오지 않아 진료가 원활히 이루어지지 않는 일이 종종 발생.
- 문제를 해결하기 위해 No Show 발생률이 높은 환자들의 특징을 파악하고, No Show 발생률을 줄일 수 있는 아이디어를 제시!!

분석 목표:
1. 예약된 환자의 일정이 필요한 이유와 이를 몇 요일 전에 예약하는 것이 좋은지 확인.
2. 나이, 성별, 예약 날짜, 진료 유형 등의 변수와 No Show 발생 여부 간의 관계 분석.
3. 예약 후 No Show 발생 비율 파악.
4. No Show 발생률을 줄이기 위한 인사이트 도출.


### 병원 노쇼 환자 데이터 분석 ###

1. 데이터 전처리 과정이 필요한 이유 및 작업
2. 데이터에서 결측치를 찾아 처리 및 제거
3. 데이터 타입 검사와 시간흐름 이상치 제거
4. 데이터와 값 오류를 찾아 처리 및 가공
5. 예측 모델을 위한 특징(변수) 추출
6. 분석에 용이하도록 데이터 타입 변환


### 분석 과정:
- 데이터 읽기와 확인
- 결측치 처리: isnull().any(axis=1) 활용
- 중복 행을 제거하여 이상치 제거
- 데이터 타입 확인 및 변환
- 데이터 요약 및 탐색적 분석
- 변수 간 상관관계 분석
- 변수 변환 및 파생 변수 생성
- 모델링 및 예측 분석
- 결과 해석 및 인사이트 도출
- No Show와 연관된 변수의 특성 파악

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#1. - 데이터 읽기와 확인
df = pd.read_csv('./data/medical.csv')

df.info()

### 2. 결측치 확인 : isnull().any(axis = 1) ###
df.isnull().any(axis=1)
#모든 곳에 적용하라는 거니까 아 열방향으로 isnull을 찾아라!인거지
df.isnull().any(axis=0)

### 3. 통계량을 이용하여 이상치 제거 ###
df.describe()

df = df[df.Age >= 0] #이 딴식으로 조건을 넣을 수도 있구나

### 4. 데이터 타입 변환 : df['No-show'] 컬럼 수치형으로 ###
df['No-show'] = df['No-show'].map({'Yes':1, 'No':0}) #매핑: 값을 의도한대로 바꿔줌!
df['No-show'].value_counts()

### 5. 데이터 타입 변환 : 날짜 관련 데이터를 datetime으로 ##
df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])
df['ScheduledDay']= pd.to_datetime(df['ScheduledDay'])
df.info()

###6. 새로운 변수 추가 : 대기기간 ###
# 일수에 대한 차이 : dt.dayofyear
df['waiting_day'] = df['AppointmentDay'].dt.dayofyear - df['ScheduledDay'].dt.dayofyear
df.describe()

### 7. 값 확인하여 이상치 제거 ###
df = df[df.waiting_day >= 0] # 0보다 큰 것만 택하는 거지 # 이때 해당 행 전체가 제거됩니다. 단순히 waiting_day 컬럼의 값만 사라지는 게 아닙니다.
df['waiting_day'].min()

df.info()

df.Age.unique()

plt.figure(figsize=(16,2))
sns.boxplot(x=df.Age)
plt.show()

df = df[df.Age <= 110]
plt.figure(figsize = (16,2))
sns.boxplot(x=df.Age)
plt.show()


### 8. 목적에 적합한 변수 추출 ###
#노쇼 줄이기
# waiting_day와 'No-show': waiting_day == 0 (방문 당일 예약한 환자)
# 방문 당일 예약한 환자 노쇼 비율
a = df[df.waiting_day==0]['waiting_day'].value_counts()
# df.waiting_day==0: waiting_day가 0인 행만 True, 나머지는 False가 됩니다.
# 조건 필터링으로 남은 DataFrame에서 waiting_day 컬럼만 선택합니다.

# 방문 당일 예약한 환자 노쇼
b = df[(df['waiting_day']==0)&(df['No-show']==1)]['waiting_day'].value_counts() #.표기법 []표기법 둘 다 가능 후자가 더 안전 #df['waiting_day']==0
b/a # waiting_day    0.046472

#--------------------------------------------------#
"""분석 목적: 방문 당일 예약한 환자는 노쇼 비율이 낮을 것이라는 가설 검증.
이유: 당일 예약이면 계획 변경 가능성이 낮고, 방문 확률이 높기 때문.
"""
### 분석 목적: 기다리는 날이 짧을수록 노쇼 비율이 낮다는 가설 검증 (10일 이하면 대기일이 짧다고 간주)
# 기다리는 날이 10일 이하
no_show = df[df['No-show'] == 1]
show = df[df['No-show'] == 0]

# hist() # 기다리는 날이 10일 이하
no_show[no_show['waiting_day'] <= 10]['waiting_day'].hist(alpha=0.7, label='no_show')
# 조건에 충족하는 데이터 미리 추출 +#df[조건][칼럼].그래프방식(옵션들)
show[show['waiting_day'] <= 10]['waiting_day'].hist(alpha=0.3, label='show') #alpha 투명도

plt.legend()
plt.show()

"""
1. 히스토그램 (Histogram)
**연속형 데이터(Continuous Data)**의 분포를 시각화
데이터를 **구간(bin)**으로 나누어 각 구간에 해당하는 데이터 개수를 막대 높이로 나타냄

2. 막대그래프 (Bar Plot)
**범주형 데이터(Categorical Data)**의 개수, 비율, 합계 등을 비교
각 막대는 독립적인 카테고리를 나타내므로 막대 사이에 공백이 있음
순서가 중요하지 않은 데이터에 사용
""""""
#2. ScheduledDay/AppointmentDay 와 'No-show'
# 예약 잡은 날짜에 따른 노쇼. 쇼 접속 비율


### 9. 노쇼의 특징 파악 정리 ###
당일 예약의 경우는 노쇼가 거의 발생하지 않는다
3월말부터 증가추세를 보이더니 4월에 노쇼 비율은 가장 높고 단순 건수는 5,6월 진료가 늘어남에 따라 노쇼 비중이 증가되는 경향을 보인다
"""
# 2. ScheduledDay/AppointmentDay와 ‘No-show’
# 예약 잡은 날짜에 따른 노쇼/쇼 건수 비교 : hist()

no_show['ScheduledDay'].hist(alpha=0.7, label='no_show')
show['ScheduledDay'].hist(alpha=0.3, label='show')

plt.legend()
plt.show()

# 병원 방문( AppointmentDay)와 'No-show' : hist()
plt.figure(figsize = (20,10))
no_show['AppointmentDay'].hist(alpha=0.7, label='no_show')
show['AppointmentDay'].hist(alpha=0.7, label='show')

plt.legend()
plt.show()

## 예를 들어, 주말에 예약한 경우 노쇼가 많거나, 특정 월에 노쇼가 많은 패턴을 발견할 수 있습니다.

##### 재방문자와 노쇼간의 관계
no_show[no_show['PatientID']]

# 재방문 환자: 환자의 병원 예약 횟수 : 환자 번호로 value_counts()
df.PatientId.value_counts().iloc[0:10] # .iloc[]는 인덱스를 사용해서 행이나 열을 선택할 때 사용합니다. 상위 10명 보여준 역할

# 상위 500명에 대한 예약 횟수 분포
df.PatientId.value_counts().iloc[0:500].hist()
#히스토그램은 데이터 분포를 보여주는 그래프로, 언제나 x축이 값의 범위, y축이 빈도수가 됩니다.
#x축 (X-axis): 데이터의 값 자체 또는 구간 (bins)
# y축 (Y-axis): 해당 구간에 속한 데이터의 개수 (빈도, Frequency)
plt.show()

#---------------------------------------------------------------------------------------------------------------------------
# PatientId와 waiting_day >= 50 & No-show == 1
df[(df['waiting_day']>=50) & (df['No-show']==1)].PatientId.value_counts().iloc[0:10]
''' 예약기간이 길수록 No-show 비율이 많다 왜 50인가 했더니 

## 알림 메시지 허용 여부와 기다리는 기간에 따른 노쇼 발생 횟수 확인
# SMS_received(x) 와 waiting_day(y), 'No-show' : barplot()
'''
sns.barplot(x='SMS_received',
            y='waiting_day',
            hue='No-show',
            data=df)
plt.show()
''' 알림메세지 허용하지 않았을 경우 기다리는 기간이 5일 이상이면 No-show 확률이 높고
    알림메시지를 허용했을 경우 기다리는 기간이 18일 이상이면 NO-show 확률이 높다
'''
# 아 barplot은 범주형 변수를 x로 두고 연속형 변수를 y로 둘 때 쓰기 좋구나
### 10. No-show와 연관하여 변수의 특성 파악 ###

# 알람허용 여부에 따른 노쇼 비율

a = len(df[(df['SMS_received'] == 0) & (df['No-show'] == 1)])
b = len(df[(df['SMS_received'] == 0) & (df['No-show'] == 0)])

print(f'SMS_received가 0일때 노쇼: {a}')
print(f'SMS_received가 0일때 쇼: {b}')
print(f'SMS_received가 0일때 노쇼비율: {a/(a+b)}')

c = len(df[(df['SMS_received'] == 1) & (df['No-show'] == 1)])
d = len(df[(df['SMS_received'] == 1) & (df['No-show'] == 0)])

print(f'SMS_received가 1일때 노쇼: {c}')
print(f'SMS_received가 1일때 쇼: {d}')
print(f'SMS_received가 1일때 노쇼비율: {c/(c+d)}')

# 알람 받기를 허용하면 노쇼 비율이 감소하네!

# 전체적으로 상관관계로 확인
# corr()로 SMS_received, wating_day와 'No-show' 간의 상관관계를 구한 뒤 heatmap()을 사용
temp = df[['waiting_day','SMS_received','No-show']].corr()
sns.heatmap(temp)
plt.show()
# 근데 상관관계가 뚜렷하진 않은데?


### 10. No-show와 연관하여 변수의 특성 파악 ###

# 1. 얼마나 많은 환자가 예정된 약속에 오지 않았는가?
sns.countplot(x='No-show', data=df)
plt.title('No-show 발생 빈도')
plt.show()

# 2. 성별에 따른 No-show 여부 차이
sns.countplot(x='Gender', hue='No-show', data=df)
plt.title('성별에 따른 No-show 여부')
plt.show()

# => 남자 보다 여자 예약환자가 높다
# 3. No-show의 남여 비율
f = len(df[(df['Gender'] == 'F') & (df['No-show'] == 1)])
m = len(df[(df['Gender'] == 'M') & (df['No-show'] == 1)])

F = df[df['Gender'] == 'F']['Gender'].value_counts()
M = df[df['Gender'] == 'M']['Gender'].value_counts()

print(f'여성 No-show 비율: {f/F.values[0]}')
print(f'남성 No-show 비율: {m/M.values[0]}')

# => 여성 : 20% , 남자 : 22% No-show => 성별에는 영향을 미치지 않는다!!!!