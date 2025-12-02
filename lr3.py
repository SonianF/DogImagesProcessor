import numpy as np
import pandas as pd
import time
import os
import scipy.stats as stats
from matplotlib import pyplot as plt
from scipy.stats import linregress
from itertools import islice

chunk_size = 100
file_name = 'global_emissions.csv'
PARQUET_FILE = "global_emissions.parquet"

if not os.path.exists(PARQUET_FILE):
    print("Создание Parquet файла...")
    chunks = pd.read_csv(file_name, chunksize=chunk_size)
    df = pd.concat(chunks)
    df.to_parquet(PARQUET_FILE)
    print("Parquet файл создан")

start = time.time()
df_csv = pd.read_csv(file_name)
csv_time = time.time() - start

start = time.time()
df_parquet = pd.read_parquet(PARQUET_FILE)
parquet_time = time.time() - start

print(f"CSV: {csv_time:.3f}с, Parquet: {parquet_time:.3f}с")
print(f"Parquet быстрее в {csv_time/parquet_time:.3f} раз")

def read_csv(file_name, chunk_size):
    for chunk in pd.read_csv(file_name, chunksize=chunk_size):
        yield chunk

def update_df(fragment_generator, column_names=['Country.Name', 'Emissions.Production.CO2.Total', 'Country.Population']):
    for fragment in fragment_generator:
        yield fragment[column_names]

def aggregate(fragment_generator, group='column_name', value=[], agg_func=[]):
    # "агрегация для стандартных функций"
    for fragment in fragment_generator:
        chunk_agg = fragment.groupby(group)[value].agg(agg_func)
        yield chunk_agg

def accumulate_stats(agg_fragment, accumulated_stats):
    accumulated_stats = accumulated_stats
    for fragment in agg_fragment:
        if fragment.empty:
            continue

        if accumulated_stats.empty:
            accumulated_stats = fragment.copy()
        else:
            accumulated_stats = accumulated_stats.add(fragment, fill_value=0)
    return accumulated_stats

def concat(list=[],  ignore_index=True):
    return pd.concat(list, ignore_index= ignore_index)

def get_first_three(data):
    return data[:3]

def get_last_three(data):
    return data[-3:]

def find_emissions_per_person(fragment_generator, column_names=['Emissions.Production.CO2.Total', 'Country.Population']):
    for fragment in fragment_generator:
        fragment = fragment.copy()
        if (fragment['Country.Population'] > 0).any():
            fragment['emissions_per_person'] = fragment['Emissions.Production.CO2.Total'] / fragment[
                'Country.Population']
        yield fragment


def sorted_countries_by_emissions(file_name, chunk_size):
    accumulated_stats = pd.DataFrame(columns=['Country.Name', 'sum', 'count'])
    csv_gen = read_csv(file_name, chunk_size)
    filtered_gen = update_df(csv_gen)
    emissions_gen = find_emissions_per_person(filtered_gen)
    agg_gen = aggregate((emissions_gen), group='Country.Name', agg_func=['sum', 'count'], value='emissions_per_person')
    df_total = accumulate_stats(agg_gen, accumulated_stats)

    df_total['average_emissions'] = df_total['sum'] / df_total['count']

    result_df = df_total['average_emissions'].reset_index().copy()
    countries = result_df.sort_values('average_emissions', ignore_index=True)

    return countries

# sorted_countries_by_emissions(file_name, chunk_size)


import pandas as pd
import numpy as np


def calculate_emissions_variance(fragment_generator, group='column_name', value=''):
    def sum_of_squares(series):
        return (series ** 2).sum()

    for fragment in fragment_generator:
        country_stats = fragment.groupby(group).agg(
            sum=(value, 'sum'),
            square_value=(value, sum_of_squares),
            count=(value, 'count')
        )
        yield country_stats


def sorted_by_spread_amount_emissions(file_name, chunk_size):
    accumulated_stats = pd.DataFrame(columns=['Country.Name', 'sum', 'square_value', 'count'])
    """3 страны с наибольшим и 3 с наименьшим разбросом суммы выбросов"""
    csv_gen = read_csv(file_name, chunk_size)
    filtered_gen = update_df(csv_gen, column_names=['Country.Name', 'Emissions.Production.CO2.Total'])

    agg_gen = calculate_emissions_variance((filtered_gen), group='Country.Name', value='Emissions.Production.CO2.Total')

    df_total = accumulate_stats(agg_gen, accumulated_stats)
    df_total['mean_emissions'] = df_total['sum'] / df_total['count']
    df_total['mean_x2'] = df_total['square_value'] / df_total['count']
    df_total['variance'] = df_total['mean_x2'] - (df_total['mean_emissions'] ** 2)
    df_total['std'] = np.sqrt(df_total['variance'])

    df_total = df_total[(df_total['variance'] > 0) & (df_total['count'] >= 2)].reset_index()
    countries = df_total.sort_values('std', ignore_index=True)

    return countries[['Country.Name', 'variance', 'std']]

# sorted_by_spread_amount_emissions(file_name, chunk_size)

def find_GDP(file_name, chunk_size):
    """Общие ВВП (GDP) и общие выбросы за период наблюдений """
    accumulated_stats = pd.DataFrame(columns=['Year', 'sum_gdp', 'sum_emission'])
    csv_gen = read_csv(file_name, chunk_size)
    filtered_gen = update_df(csv_gen, column_names=['Year', 'Country.GDP', 'Emissions.Production.CO2.Total'])

    agg_gen = aggregate((filtered_gen), group='Year', agg_func=['sum'],
                        value=['Country.GDP', 'Emissions.Production.CO2.Total'])
    df_total = accumulate_stats(agg_gen, accumulated_stats).reset_index()
    df_total.columns = ['Year', 'sum_gdp', 'sum_emission']

    return df_total

# find_GDP(file_name, chunk_size)

def additional_analysis(file_name, columns=['Country.Population', 'Emissions.Production.CO2.Total']):
    """Корреляция между населением и выбросами"""
    df = pd.read_parquet(file_name, columns=columns)
    df_clean = df.query('(`Country.Population`> 0) & (`Emissions.Production.CO2.Total`> 0)').dropna()
    df_clean['correlation'] = df_clean['Country.Population'].corr(df_clean['Emissions.Production.CO2.Total'])
    return df_clean


def show_results():
    fig, axes = plt.subplots(4, 1, figsize=(12, 18))
    fig.tight_layout(h_pad=10)
    ax1, ax2, ax3, ax4 = axes

    # график для первого задания
    countries = sorted_countries_by_emissions(file_name, chunk_size)
    top_countries = concat([get_first_three(countries), get_last_three(countries)], ignore_index=False)
    colors = ['green'] * 3 + ['red'] * 3
    ax1.bar(range(len(top_countries)), top_countries['average_emissions'], color=colors)
    ax1.set_xticks(range(len(top_countries['Country.Name'])))
    ax1.set_xticklabels(top_countries['Country.Name'], rotation=45, ha='right')
    ax1.set_title("3 самые «зеленые» и 3 самые «грязные» страны по выбросам на душу")
    ax1.set_ylabel("Выбросы на душу населения")
    ax1.set_yscale("log")

    # график для второго задания
    countries = sorted_by_spread_amount_emissions(file_name, chunk_size)
    top_countries = concat([get_first_three(countries), get_last_three(countries)], ignore_index=False)
    ax2.bar(top_countries['Country.Name'], height=top_countries['variance'])
    ax2.set_title('Страны с наименьшим и наибольшим разбросом выбросов')
    ax2.set_ylabel('Уровень выбросов CO2')
    ax2.tick_params(axis='x', rotation=45)
    ax2.set_yscale("log")

    # график для третьего задания
    years = find_GDP(file_name, chunk_size)
    gdp = years['sum_gdp']
    emissions = years['sum_emission']
    gdp_normalized = (gdp - np.min(gdp)) / (np.max(gdp) - np.min(gdp))
    emissions_normalized = (emissions - np.min(emissions)) / (np.max(emissions) - np.min(emissions))

    ax3.plot(years['Year'], gdp_normalized, marker='o', label='Нормализованный ВВП')
    ax3.plot(years['Year'], emissions_normalized, marker='s', label='Нормализованные выбросы')
    ax3.set_title('Динамика ВВП и выбросов CO2 за период наблюдений')
    ax3.set_xlabel('Год')
    ax3.set_ylabel('Нормализованные значения')
    ax3.legend()
    ax3.grid(True)

    # график для доп задания
    data = additional_analysis(PARQUET_FILE)
    ax4.scatter(data['Country.Population'], data['Emissions.Production.CO2.Total'], alpha=0.5)
    ax4.set_title(f'Корреляция между населением и выбросами\n(corr = {data['correlation'].mean():.3f})')
    ax4.set_xlabel('Население')
    ax4.set_ylabel('Выбросы CO2')
    ax4.set_yscale("log")
    ax4.set_xscale("log")

    if len(data['Country.Population']) > 1:
        slope, intercept, r_value, p_value, std_err = linregress(data['Country.Population'],
                                                                 data['Emissions.Production.CO2.Total'])
        line_x = np.array([min(data['Country.Population']), max(data['Country.Population'])])
        line_y = intercept + slope * line_x
        ax4.plot(line_x, line_y, 'r-', label='Линия регрессии')
        ax4.legend()

    plt.show()


show_results()
