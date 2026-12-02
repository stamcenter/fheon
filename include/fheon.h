/*********************************************************************************************************************** 
*
* @author: Nges Brian, Njungle 
*
* MIT License
* Copyright (c) 2025 Secure, Trusted and Assured Microelectronics, Arizona State University

* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:

* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.

* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
********************************************************************************************************************/

/**
 * @file fheon.h
 * @brief All of FHEON in one include: `#include <fheon.h>`
 *
 * The CKKS context and keys (HEController), the inference controllers (StandardController and DiagonalController for
 * one input, StandardBatchController for a batch of inputs), the encrypted training controllers and the data / image
 * helpers; everything is in namespace fheon. The single headers (`#include "fheon/<group>/<Header>.h"`) work as well
 * and compile faster when only a part is needed.
 */

#ifndef FHEON_FHEON_H
#define FHEON_FHEON_H

#include "fheon/version.h"
#include "fheon/core/HEController.h"

#include "fheon/inference/ANNController.h"
#include "fheon/inference/StandardController.h"
#include "fheon/inference/DiagonalController.h"
#include "fheon/inference/StandardBatchController.h"

#include "fheon/training/TrainForwardPassController.h"
#include "fheon/training/TrainBackwardPassController.h"
#include "fheon/training/TrainSupportController.h"
#include "fheon/training/TrainStandardForwardPassController.h"
#include "fheon/training/TrainStandardBackwardPassController.h"

#include "fheon/utils/Utils.h"
#include "fheon/utils/UtilsData.h"
#include "fheon/utils/UtilsBatchData.h"
#include "fheon/utils/UtilsImage.h"
#include "fheon/utils/UtilsTraining.h"

#endif  // FHEON_FHEON_H
