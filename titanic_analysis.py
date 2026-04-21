import pandas as pd
import io
import sys

# Redirect stdout to capture all print output
output_lines = []

def p(text=""):
    print(text)
    output_lines.append(str(text))

# ============================================================
# 1. Generar DataFrame
# ============================================================
df = pd.read_csv("titanic.csv")

p("=" * 70)
p("ACTIVIDAD: ANÁLISIS DEL DATASET TITANIC")
p("=" * 70)

# ============================================================
# 2. Dimensiones, número de datos, columnas, filas, tipos,
#    10 primeras y 10 últimas filas
# ============================================================
p("\n--- 2. INFORMACIÓN GENERAL DEL DATAFRAME ---")
p(f"Dimensiones (filas x columnas): {df.shape}")
p(f"Número total de datos (celdas): {df.size}")
p(f"Número de filas: {df.shape[0]}")
p(f"Número de columnas: {df.shape[1]}")
p(f"\nNombres de las columnas:\n{list(df.columns)}")
p(f"\nÍndices de filas (primeros 5): {list(df.index[:5])} ... (hasta {df.index[-1]})")
p(f"\nTipos de datos por columna:\n{df.dtypes}")
p(f"\n--- 10 PRIMERAS FILAS ---\n{df.head(10).to_string()}")
p(f"\n--- 10 ÚLTIMAS FILAS ---\n{df.tail(10).to_string()}")

# ============================================================
# 3. Pasajero con identificador 148
# ============================================================
p("\n--- 3. DATOS DEL PASAJERO CON ID 148 ---")
pasajero_148 = df[df["PassengerId"] == 148]
p(pasajero_148.to_string())

# ============================================================
# 4. Filas pares del DataFrame
# ============================================================
p("\n--- 4. FILAS PARES DEL DATAFRAME (índice 0, 2, 4, ...) ---")
filas_pares = df[df.index % 2 == 0]
p(f"Total de filas pares: {len(filas_pares)}")
p(filas_pares.head(10).to_string())
p("... (mostrando primeras 10 de las filas pares)")

# ============================================================
# 5. Nombres en primera clase ordenados alfabéticamente
# ============================================================
p("\n--- 5. NOMBRES DE PASAJEROS EN PRIMERA CLASE (ordenados alfabéticamente) ---")
primera_clase = df[df["Pclass"] == 1]["Name"].sort_values().reset_index(drop=True)
p(f"Total pasajeros en 1ª clase: {len(primera_clase)}")
for i, nombre in enumerate(primera_clase, 1):
    p(f"  {i:3}. {nombre}")

# ============================================================
# 6. Porcentaje de supervivientes y fallecidos
# ============================================================
p("\n--- 6. PORCENTAJE DE SUPERVIVIENTES Y FALLECIDOS ---")
total = len(df)
sobrevivieron = df["Survived"].sum()
murieron = total - sobrevivieron
p(f"Total pasajeros:      {total}")
p(f"Sobrevivieron:        {sobrevivieron}  ({sobrevivieron/total*100:.2f}%)")
p(f"Murieron:             {murieron}  ({murieron/total*100:.2f}%)")

# ============================================================
# 7. Porcentaje de supervivientes en cada clase
# ============================================================
p("\n--- 7. PORCENTAJE DE SUPERVIVIENTES POR CLASE ---")
por_clase = df.groupby("Pclass")["Survived"].agg(["sum", "count"])
por_clase.columns = ["Sobrevivieron", "Total"]
por_clase["Porcentaje (%)"] = (por_clase["Sobrevivieron"] / por_clase["Total"] * 100).round(2)
por_clase.index.name = "Clase"
p(por_clase.to_string())

# ============================================================
# 8. Eliminar pasajeros con edad desconocida
# ============================================================
p("\n--- 8. ELIMINAR PASAJEROS CON EDAD DESCONOCIDA ---")
p(f"Filas antes de eliminar:  {len(df)}")
p(f"Pasajeros sin edad:       {df['Age'].isna().sum()}")
df = df.dropna(subset=["Age"])
p(f"Filas después de eliminar: {len(df)}")

# ============================================================
# 9. Edad media de mujeres por clase
# ============================================================
p("\n--- 9. EDAD MEDIA DE MUJERES POR CLASE ---")
mujeres = df[df["Sex"] == "female"]
edad_media = mujeres.groupby("Pclass")["Age"].mean().round(2)
edad_media.index.name = "Clase"
edad_media.name = "Edad Media (años)"
p(edad_media.to_string())

# ============================================================
# 10. Nueva columna booleana: menor de edad
# ============================================================
p("\n--- 10. COLUMNA 'EsMenorDeEdad' (True si Age < 18) ---")
df["EsMenorDeEdad"] = df["Age"] < 18
p(f"Menores de edad:  {df['EsMenorDeEdad'].sum()}")
p(f"Mayores de edad:  {(~df['EsMenorDeEdad']).sum()}")
p("\nPrimeras 10 filas con la nueva columna (PassengerId, Age, EsMenorDeEdad):")
p(df[["PassengerId", "Name", "Age", "EsMenorDeEdad"]].head(10).to_string())

# ============================================================
# 11. Porcentaje de menores y mayores que sobrevivieron por clase
# ============================================================
p("\n--- 11. PORCENTAJE DE MENORES Y MAYORES QUE SOBREVIVIERON POR CLASE ---")
resultado = df.groupby(["Pclass", "EsMenorDeEdad"])["Survived"].agg(["sum", "count"])
resultado.columns = ["Sobrevivieron", "Total"]
resultado["Porcentaje (%)"] = (resultado["Sobrevivieron"] / resultado["Total"] * 100).round(2)
resultado.index.names = ["Clase", "EsMenor"]
resultado = resultado.reset_index()
resultado["Grupo"] = resultado["EsMenor"].map({True: "Menor de edad", False: "Mayor de edad"})
resultado_final = resultado[["Clase", "Grupo", "Sobrevivieron", "Total", "Porcentaje (%)"]].set_index(["Clase", "Grupo"])
p(resultado_final.to_string())

p("\n" + "=" * 70)
p("FIN DEL ANÁLISIS")
p("=" * 70)

# Save output to file
with open("/home/claude/output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print("\n✅ Análisis completado. Output guardado en output.txt")
