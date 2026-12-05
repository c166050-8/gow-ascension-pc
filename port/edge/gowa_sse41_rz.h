/* SSE4.1 (sem AVX/FMA) para os nucleos nativos do EDGE na build Compativel (x86-64-v2, SPU_SX_RZ).
 *
 * Premissa (a mesma da build portatil): a thread da SPU roda com MXCSR em arredondamento para ZERO (RZ).
 *
 * gowa_fmadd_rz_ps(a,b,c) = a*b + c com UM unico arredondamento para zero, igual ao vfmadd..ps sob MXCSR RZ.
 * Sem FMA em hardware, usa double: a*b de dois floats cabe exato em double (24x24 = 48 bits < 53); a soma em double
 * (RZ) trunca para 53 bits; a conversao final para float (RZ) trunca para 24. Truncar para uma grade mais fina e depois
 * para uma mais grossa e o mesmo que truncar direto para a mais grossa, entao o resultado e exatamente o da FMA fundida
 * (inclusive denormais do float, saturacao em FLT_MAX e +0 numa soma exata de sinais opostos). */
#ifndef GOWA_SSE41_RZ_H
#define GOWA_SSE41_RZ_H
#include <immintrin.h>

static inline __m128 gowa_fmadd_rz_ps(__m128 a, __m128 b, __m128 c)
{
    const __m128d plo = _mm_mul_pd(_mm_cvtps_pd(a), _mm_cvtps_pd(b));
    const __m128d phi = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(a, a)), _mm_cvtps_pd(_mm_movehl_ps(b, b)));
    const __m128d slo = _mm_add_pd(plo, _mm_cvtps_pd(c));
    const __m128d shi = _mm_add_pd(phi, _mm_cvtps_pd(_mm_movehl_ps(c, c)));
    return _mm_movelh_ps(_mm_cvtpd_ps(slo), _mm_cvtpd_ps(shi));
}
#endif
