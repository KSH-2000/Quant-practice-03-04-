import pandas as pd
import matplotlib
import yfinance as yf
import matplotlib.pyplot as plt
from pylab import mpl
import numpy as np
import matplotlib.ticker as mtick

def SMAVectorBacktestor(ticker, SMA_short, SMA_long, start_date, end_date):
    data = yf.download(ticker, start=start_date,end=end_date)['Close']
    data['SMA_S'] = data[ticker].rolling(SMA_short).mean()
    data['SMA_L'] = data[ticker].rolling(SMA_long).mean()
    
    #최신 Matplotlib 버전과 호환되는 안전한 테마 설정
    plt.style.use('seaborn-v0_8-whitegrid')
    #고화질 및 폰트 세팅
    mpl.rcParams['savefig.dpi'] = 300
    mpl.rcParams['font.family'] = 'serif'

    data['position'] = np.where(data['SMA_S'] > data['SMA_L'], 1, -1)
    data.dropna(inplace=True) # SMA_S or SMA_L가 없는 행은 버리기

    data['returns'] = np.log(data[ticker]/data[ticker].shift(1))

    #strategy return = 전기 포지션 * 당기 return
    data['strategy returns'] = data['position'].shift(1) * data['returns']

    data['cum_ret']=data['returns'].cumsum().apply(np.exp) #누적 수익률
    data['cum_strategy_ret']=data['strategy returns'].cumsum().apply(np.exp) #누적 수익률
    data['cum_strategy_max']=data['cum_strategy_ret'].cummax() #직전 최고점
    data['drawdown'] = data['cum_strategy_max'] - data['cum_strategy_ret'] #직전 최고점 대비 하락율
    MDD = data['drawdown'].max() #MDD
    MDD_date = data['drawdown'].idxmax() #MDD 찍은 날
    temp = data['drawdown'][data['drawdown'] == 0] #직전 최고점 돌파일
    periods = (temp.index[1:].to_pydatetime() - temp.index[:-1].to_pydatetime()) #하락 기간
    max_period_idx = periods.argmax() #가장 길었던 기간이 몇번째인지
    mdd_start = temp.index[:-1][max_period_idx] #전고점 찍은 날
    mdd_end = temp.index[1:][max_period_idx] #전고점 회복한 날
    MDD_Dur=periods.max().days #최장하락기간

    print('''SMA Vector Backtesting Result
basic return : %.2f%%
strategy return : %.2f%%
Maximum drawdown : %.2f%% (%s)
Max drawdown duration : %d days(%s ~ %s)'''%(np.exp(data['returns'].sum())*100, np.exp(data['strategy returns'].sum())*100, data['drawdown'].max()*100,MDD_date.strftime('%Y-%m-%d'),MDD_Dur,mdd_start.strftime('%Y-%m-%d'),mdd_end.strftime('%Y-%m-%d')))

    # 1. 그래프 그리기 (ax 객체를 받아서 후속 설정을 해야 해)
    ax = data[['cum_ret', 'cum_strategy_ret', 'cum_strategy_max']].plot(figsize=(10, 6))
    # 2. 범례 직접 지정하기 (순서대로 매칭됨)
    ax.legend(['Basic Return', 'Strategy Return', 'Peak Return'], fontsize=11)
    # 3. 타이틀 여러 줄로 설정 (줄바꿈 \n 사용)
    ax.set_title(
        f"SMA Strategy Backtesting ({ticker})\n"
        f"Period: {start_date} ~ {end_date} | Window: {SMA_short}days & {SMA_long}days",
        fontsize=14, pad=15
    )
    # 4. Y축 제목 설정
    ax.set_ylabel("Cumulative Return", fontsize=12)
    # 5. Y축 단위를 백분율(%)로 변경 
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    plt.show()

    