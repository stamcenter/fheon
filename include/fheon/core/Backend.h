/***********************************************************************************************************************
*
* @author: Nges Brian, Njungle
*
* MIT License
* Copyright (c) 2025 Secure, Trusted and Assured Microelectronics, Arizona State University
********************************************************************************************************************/

#ifndef FHEON_BACKEND_H
#define FHEON_BACKEND_H

/**
 * The OpenFHE types FHEON evaluates with (CKKS, OpenFHE on the CPU):
 *
 *   HEContext : the crypto context the controllers evaluate with
 *   Ctext     : ciphertext
 *   Ptext     : plaintext
 *
 * The keys (lbcrypto::KeyPair, PublicKey, PrivateKey) and their serialization are OpenFHE's.
 */

#include <openfhe.h>

#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

namespace fheon {

using HEContext = lbcrypto::CryptoContext<lbcrypto::DCRTPoly>;
using Ctext = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
using Ptext = lbcrypto::Plaintext;

namespace backend {

using CpuContext = lbcrypto::CryptoContext<lbcrypto::DCRTPoly>;

/** the evaluation context of an OpenFHE context (multDepth: multiplicative depth of its parameters) */
inline HEContext make_context(const CpuContext& cc, uint32_t multDepth, lbcrypto::SecretKeyDist dist) {
    (void)multDepth;
    (void)dist;
    return cc;
}

/** the OpenFHE context of an evaluation context (parameters, key maps, serialization) */
inline CpuContext cpu_context(const HEContext& cc) {
    return cc;
}

/** number of RNS towers of a ciphertext */
inline uint32_t num_towers(const HEContext& cc, const Ctext& ct) {
    (void)cc;
    return static_cast<uint32_t>(ct->GetElements()[0].GetNumOfElements());
}

/** number of RNS towers of a fresh ciphertext of the context (the full modulus chain) */
inline uint32_t context_towers(const HEContext& cc) {
    return static_cast<uint32_t>(cc->GetCryptoParameters()->GetElementParams()->GetParams().size());
}

}  // namespace backend

}  // namespace fheon

#endif  // FHEON_BACKEND_H
