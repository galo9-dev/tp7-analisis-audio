import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
from IPython.display import Audio, display

# ─────────────────────────────────────────────
# CONFIGURACIÓN - cambiá las rutas si es necesario
# ─────────────────────────────────────────────
ARCHIVO_ORIGINAL = "AnalisisTextos.mp3"
ARCHIVO_SAMPLEADO = "AnalisisTextos_44100.wav"

# ══════════════════════════════════════════════
# PUNTO 4 - Vector de señal, elementos, fs y duración
# ══════════════════════════════════════════════
print("=" * 50)
print("PUNTO 4 - Análisis con Python")
print("=" * 50)

# Cargamos el audio sampleado (WAV)
signal, fs = librosa.load(ARCHIVO_SAMPLEADO, sr=None, mono=True)

# Segmentamos: tomamos los primeros 3 segundos como muestra
duracion_segmento = 3  # segundos
muestras_segmento = int(fs * duracion_segmento)
signal_segmentada = signal[:muestras_segmento]

print(f"\nVector de la señal segmentada (primeros 20 valores):")
print(signal_segmentada[:20])

print(f"\nCantidad de elementos de la muestra: {len(signal_segmentada)}")
print(f"Frecuencia de muestreo: {fs} Hz")
print(f"Duración total del audio: {len(signal) / fs:.2f} segundos")

# ══════════════════════════════════════════════
# PUNTO 5 - Imprimir (graficar) la señal sonora
# ══════════════════════════════════════════════
print("\n" + "=" * 50)
print("PUNTO 5 - Gráfico de la señal sonora")
print("=" * 50)

tiempo = np.linspace(0, len(signal) / fs, num=len(signal))

plt.figure(figsize=(12, 4))
plt.plot(tiempo, signal, color='steelblue', linewidth=0.5)
plt.title("Señal Sonora - AnalisisTextos_44100.wav")
plt.xlabel("Tiempo (segundos)")
plt.ylabel("Amplitud")
plt.grid(True)
plt.tight_layout()
plt.savefig("senal_sonora.png", dpi=150)
plt.show()
print("Gráfico guardado como 'senal_sonora.png'")

# ══════════════════════════════════════════════
# PUNTO 6 - Reproducir la señal original
# ══════════════════════════════════════════════
print("\n" + "=" * 50)
print("PUNTO 6 - Reproduciendo la señal original")
print("=" * 50)

display(Audio(data=signal, rate=fs))

# ══════════════════════════════════════════════
# PUNTO 7 - Modificar frecuencia de muestreo
# ══════════════════════════════════════════════
print("\n" + "=" * 50)
print("PUNTO 7 - Modificación de frecuencia de muestreo")
print("=" * 50)

# --- MÁS LENTO: bajamos la fs al reproducir (22050 Hz en vez de 44100)
fs_lento = fs // 2  # 22050 Hz
print(f"\nReproduciendo MÁS LENTO (fs={fs_lento} Hz):")
display(Audio(data=signal, rate=fs_lento))

# --- MÁS RÁPIDO: subimos la fs al reproducir (88200 Hz)
fs_rapido = fs * 2  # 88200 Hz
print(f"\nReproduciendo MÁS RÁPIDO (fs={fs_rapido} Hz):")
display(Audio(data=signal, rate=fs_rapido))

print("""
¿Qué sucede con el sonido?
- Al BAJAR la frecuencia de muestreo (22050 Hz): el audio se reproduce
  más LENTO y con un tono más GRAVE. Esto ocurre porque se "estira"
  la señal en el tiempo, reproduciendo menos muestras por segundo.

- Al SUBIR la frecuencia de muestreo (88200 Hz): el audio se reproduce
  más RÁPIDO y con un tono más AGUDO. Se "comprime" la señal en el
  tiempo, reproduciendo más muestras por segundo de las que fueron grabadas.
""")

# ══════════════════════════════════════════════
# PUNTO 8 - Bajar la calidad del audio
# ══════════════════════════════════════════════
print("\n" + "=" * 50)
print("PUNTO 8 - Bajar la calidad del audio")
print("=" * 50)

# Reducimos la resolución de bits: de float32 a int8 (muy baja calidad)
signal_baja_calidad = (signal * 127).astype(np.int8).astype(np.float32) / 127

print("Reproduciendo señal con BAJA CALIDAD (resolución de 8 bits):")
display(Audio(data=signal_baja_calidad, rate=fs))

print("""
¿Cuál es el proceso?
- El audio original tiene resolución de 32 bits flotante (float32),
  lo que permite representar amplitudes con mucha precisión.

- Al convertir a 8 bits (int8), cada muestra solo puede tomar 256
  valores distintos (de -128 a 127) en vez de millones.

- Esto genera RUIDO DE CUANTIZACIÓN: una distorsión audible
  porque se pierden los valores intermedios de amplitud.

- El resultado es un audio más "sucio", con ruido de fondo
  y menor fidelidad, especialmente notable en sonidos suaves.
""")

print("=" * 50)
print("¡Análisis completo!")
print("=" * 50)