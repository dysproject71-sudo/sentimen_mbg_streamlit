-- ============================================================
--  DATABASE: db_sentimen_mbg
--  Sistem Analisis Sentimen Program Makan Bergizi Gratis
-- ============================================================

CREATE DATABASE IF NOT EXISTS db_sentimen_mbg
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE db_sentimen_mbg;

-- -------------------------------------------------------
-- Tabel: users
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    username      VARCHAR(50)  NOT NULL UNIQUE,
    password      VARCHAR(255) NOT NULL,
    nama_lengkap  VARCHAR(100) NOT NULL,
    role          ENUM('admin','user') NOT NULL DEFAULT 'user',
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- Akun default admin
INSERT INTO users (username, password, nama_lengkap, role)
VALUES ('admin', 'admin123', 'Administrator', 'admin')
ON DUPLICATE KEY UPDATE username = username;

-- -------------------------------------------------------
-- Tabel: dataset_sentimen
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS dataset_sentimen (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    username         VARCHAR(100),
    datetime         DATETIME,
    text             TEXT,
    skor_sentimen    FLOAT,
    n_kata_positif   INT,
    n_kata_negatif   INT,
    label            VARCHAR(20),
    created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- -------------------------------------------------------
-- Tabel: hasil_evaluasi
-- -------------------------------------------------------
CREATE TABLE IF NOT EXISTS hasil_evaluasi (
    id               INT AUTO_INCREMENT PRIMARY KEY,
    nama_model       VARCHAR(50)  NOT NULL,
    accuracy         FLOAT,
    precision_score  FLOAT,
    recall           FLOAT,
    f1_score         FLOAT,
    tanggal_evaluasi TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;
