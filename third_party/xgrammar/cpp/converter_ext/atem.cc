/*!
 *  Copyright (c) 2024 by Contributors
 * \file xgrammar/converter_ext/atem.cc
 * \brief ATEM XML parameter format (Muse Glimmer): <atem:parameter name="KEY">VALUE</atem:parameter>.
 */
#include "../json_schema_converter_ext.h"

namespace xgrammar {
namespace converter_ext {

XMLWrapper GetAtemXMLWrapper() {
  return {"<atem:parameter name=\"", "\">", "", "</atem:parameter>\n"};
}

}  // namespace converter_ext

}  // namespace xgrammar
