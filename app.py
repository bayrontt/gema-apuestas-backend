import requests
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from scipy.stats import poisson
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Configuración de API externa
API_FOOTBALL_KEY = os.environ.get('API_FOOTBALL_KEY', '')  # Obtén tu clave en api-football.com
API_FOOTBALL_HOST = 'v3.football.api-sports.io'

# Cache simple para evitar muchas llamadas a la API
cache_equipos = {}
cache_estadisticas = {}

def buscar_equipo_por_nombre(nombre_equipo):
    """
    Busca un equipo por nombre en la API de fútbol
    """
    if nombre_equipo in cache_equipos:
        return cache_equipos[nombre_equipo]
    
    url = "https://v3.football.api-sports.io/teams"
    headers = {
        'x-rapidapi-key': API_FOOTBALL_KEY,
        'x-rapidapi-host': API_FOOTBALL_HOST
    }
    params = {'search': nombre_equipo}
    
    try:
        response = requests.get(url, headers=headers, params=params)
        if response.status_code == 200:
            data = response.json()
            if data['response']:
                equipo = data['response'][0]['team']
                cache_equipos[nombre_equipo] = equipo
                return equipo
    except Exception as e:
        print(f"Error buscando equipo: {e}")
    
    return None

def obtener_estadisticas_equipo(team_id, liga_id=71, temporada=2024):
    """
    Obtiene estadísticas de un equipo específico
    Por defecto: Liga colombiana (71), temporada actual
    """
    cache_key = f"{team_id}_{liga_id}_{temporada}"
    if cache_key in cache_estadisticas:
        return cache_estadisticas[cache_key]
    
    url = "https://v3.football.api-sports.io/teams/statistics"
    headers = {
        'x-rapidapi-key': API_FOOTBALL_KEY,
        'x-rapidapi-host': API_FOOTBALL_HOST
    }
    params = {
        'team': team_id,
        'league': liga_id,
        'season': temporada
    }
    
    try:
        response = requests.get(url, headers=headers, params=params)
        if response.status_code == 200:
            data = response.json()
            if data['response']:
                stats = data['response']
                cache_estadisticas[cache_key] = stats
                return stats
    except Exception as e:
        print(f"Error obteniendo estadísticas: {e}")
    
    return None

def calcular_promedios_goles(estadisticas, local=True):
    """
    Calcula promedios de goles a favor y en contra desde estadísticas de API
    """
    if not estadisticas:
        # Valores por defecto si no hay datos
        return 1.5, 1.2
    
    try:
        if local:
            gf = estadisticas.get('goals', {}).get('for', {}).get('total', {}).get('home', 0)
            gc = estadisticas.get('goals', {}).get('against', {}).get('total', {}).get('home', 0)
            partidos = estadisticas.get('fixtures', {}).get('played', {}).get('home', 1)
        else:
            gf = estadisticas.get('goals', {}).get('for', {}).get('total', {}).get('away', 0)
            gc = estadisticas.get('goals', {}).get('against', {}).get('total', {}).get('away', 0)
            partidos = estadisticas.get('fixtures', {}).get('played', {}).get('away', 1)
        
        # Evitar división por cero
        partidos = max(partidos, 1)
        
        gf_promedio = gf / partidos
        gc_promedio = gc / partidos
        
        return gf_promedio, gc_promedio
    except:
        return 1.5, 1.2

def obtener_datos_equipo(nombre_equipo, es_local=True):
    """
    Obtiene todos los datos necesarios para un equipo
    """
    # Buscar equipo por nombre
    equipo = buscar_equipo_por_nombre(nombre_equipo)
    
    if not equipo:
        # Si no encuentra el equipo, usar valores por defecto
        return {
            'nombre': nombre_equipo,
            'gf_promedio': 1.5 if es_local else 1.3,
            'gc_promedio': 1.2 if es_local else 1.4
        }
    
    # Obtener estadísticas
    estadisticas = obtener_estadisticas_equipo(equipo['id'])
    
    if estadisticas:
        gf, gc = calcular_promedios_goles(estadisticas, local=es_local)
        return {
            'nombre': equipo['name'],
            'gf_promedio': gf,
            'gc_promedio': gc,
            'id': equipo['id'],
            'logo': equipo.get('logo')
        }
    else:
        return {
            'nombre': equipo['name'],
            'gf_promedio': 1.5 if es_local else 1.3,
            'gc_promedio': 1.2 if es_local else 1.4
        }

def calcular_probabilidades(gf_local, gc_local, gf_visit, gc_visit):
    """
    Modelo de Poisson doble adaptado para usar los promedios calculados
    """
    lambda_local = gf_local * gc_visit  # fuerza ofensiva local vs defensa visitante
    lambda_visit = gf_visit * gc_local  # fuerza ofensiva visitante vs defensa local
    
    max_goles = 10
    prob_local = 0
    prob_empate = 0
    prob_visit = 0
    
    for i in range(max_goles + 1):
        for j in range(max_goles + 1):
            prob = poisson.pmf(i, lambda_local) * poisson.pmf(j, lambda_visit)
            if i > j:
                prob_local += prob
            elif i == j:
                prob_empate += prob
            else:
                prob_visit += prob
                
    # Normalizar para asegurar que suman 1
    total = prob_local + prob_empate + prob_visit
    return prob_local/total, prob_empate/total, prob_visit/total

def calcular_cuotas_justas(prob_local, prob_empate, prob_visit):
    """Cuota justa (sin margen de casa)"""
    return {
        'local': 1 / prob_local if prob_local > 0 else 1000,
        'empate': 1 / prob_empate if prob_empate > 0 else 1000,
        'visitante': 1 / prob_visit if prob_visit > 0 else 1000
    }

def aplicar_margen_casa(cuotas_justas, margen=0.10):
    """Aplica un margen de beneficio típico de las casas de apuestas"""
    factor = 1 + margen
    return {
        'local': round(cuotas_justas['local'] / factor, 2),
        'empate': round(cuotas_justas['empate'] / factor, 2),
        'visitante': round(cuotas_justas['visitante'] / factor, 2)
    }

def encontrar_mejor_opcion(prob_local, prob_empate, prob_visit, cuotas_bet, cuotas_wplay):
    """Calcula el valor esperado y devuelve la mejor opción entre ambas casas"""
    opciones = []
    for casa, cuotas in [('Betplay', cuotas_bet), ('Wplay', cuotas_wplay)]:
        for tipo, prob in [('Local', prob_local), ('Empate', prob_empate), ('Visitante', prob_visit)]:
            cuota = cuotas[tipo.lower()]
            valor = prob * cuota - 1
            opciones.append({
                'casa': casa,
                'tipo': tipo,
                'cuota': round(cuota, 2),
                'valor': round(valor, 4)
            })
    mejor = max(opciones, key=lambda x: x['valor'])
    return mejor

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    local_nombre = data['local']
    visitante_nombre = data['visitante']
    genero = data['genero']  # Nota: la API no separa por género, es solo para mantener compatibilidad
    
    try:
        # Obtener datos de ambos equipos en tiempo real
        datos_local = obtener_datos_equipo(local_nombre, es_local=True)
        datos_visit = obtener_datos_equipo(visitante_nombre, es_local=False)
        
        # Calcular probabilidades
        prob_local, prob_empate, prob_visit = calcular_probabilidades(
            datos_local['gf_promedio'], datos_local['gc_promedio'],
            datos_visit['gf_promedio'], datos_visit['gc_promedio']
        )
        
        # Cuotas justas
        cuotas_justas = calcular_cuotas_justas(prob_local, prob_empate, prob_visit)
        
        # Cuotas con margen
        cuotas_bet = aplicar_margen_casa(cuotas_justas, margen=0.12)
        cuotas_wplay = aplicar_margen_casa(cuotas_justas, margen=0.10)
        
        # Mejor opción
        mejor = encontrar_mejor_opcion(prob_local, prob_empate, prob_visit, cuotas_bet, cuotas_wplay)
        
        # Respuesta
        response = {
            'success': True,
            'local': datos_local['nombre'],
            'visitante': datos_visit['nombre'],
            'genero': genero,
            'probabilidades': {
                'local': round(prob_local, 3),
                'empate': round(prob_empate, 3),
                'visitante': round(prob_visit, 3)
            },
            'cuotas': {
                'betplay': cuotas_bet,
                'wplay': cuotas_wplay
            },
            'mejor_opcion': mejor,
            'estadisticas': {
                'local': {
                    'gf_promedio': round(datos_local['gf_promedio'], 2),
                    'gc_promedio': round(datos_local['gc_promedio'], 2)
                },
                'visitante': {
                    'gf_promedio': round(datos_visit['gf_promedio'], 2),
                    'gc_promedio': round(datos_visit['gc_promedio'], 2)
                }
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'API funcionando correctamente'})

if __name__ == '__main__':
    app.run(debug=True)